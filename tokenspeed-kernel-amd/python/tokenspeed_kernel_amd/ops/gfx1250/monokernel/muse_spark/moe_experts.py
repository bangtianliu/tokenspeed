# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""MXFP4 experts of one Muse Spark TP4 rank (8 picks a row).

Every rank holds all 256 experts, each sharded over its intermediate
dimension: the rank's 1024 of 4096. The stages read the regular path's
gfx1250 expert weights in place (``preprocess_gluon_mxfp4_gfx1250_moe_
weights``: E2M1 bytes N-major, preshuffled E8M0 scales) through
:mod:`..mxgemv`.

As on gfx950 (``ops/gfx950/monokernel/muse_spark/moe_experts.py``), the
launch's rows pick ``U`` distinct experts. A pick owns its expert when no
earlier row picked it; slot ``i`` is the ``i``-th owning pick in (row,
pick) order, and slot lane ``l`` runs slots ``l, l + 8, ...``. Each slot's
weights stream once, for every row: the scaled WMMA takes 16 rows anyway,
so a slot multiplies all of the launch's rows and publishes only the rows
that picked its expert, under that row's pick.

* slt, 1 task: the slot table, slot-major, as plain words in row 0 under
  one flag (``sltf``): a word a slot (its expert, and the slot count in the
  high half), then each slot's row picks (for row ``r``, the pick of ``r``
  that chose the slot's expert, or -1).
* xq, a task a K half of a row: polls the row's whole pooled values
  (``cg``), applies the pre-expert RMS norm and gain, rounds to BF16 and
  quantizes the half to MXFP4 (the regular path's rule,
  ``mxfp4_codes_gfx1250``), then publishes the E2M1 bytes and E8M0 scales
  as plain words under one flag (``xqf``).
* ex1, 256 tasks: lane ``l``, 128 of the 2048 interleaved gate / up
  columns, a K half (2048 values: 132 KiB of weights a slot). Half-0
  tasks put their FP32 sums (``p1``); half-1 tasks poll them, add their
  own (half 0 first), apply SwiGLU (``silu(gate) up``), round to BF16 and
  quantize the 64 intermediate values (two MXFP4 blocks), and put them in
  ``h1`` (8 words of E2M1 bytes and a pair of scale bytes a block). The
  half-1 task replaces gfx950's separate exr stage: it streams its half
  while half 0 streams the other, so the combine costs one hop either way.
* ex2, 256 tasks: lane ``l`` of 16 (slots ``l, l + 16, ...``), 256 of the
  4096 output columns over the rank's 1024 intermediate values (132 KiB a
  slot): twice ex1's lanes, so a lane runs half as many slots in series,
  each with its poll, barrier and puts. A task polls the slot's
  rows' intermediates into LDS, runs the slot, rounds to BF16 and puts the
  rows' partials to every rank (``rr``: [source rank][pick][column] a
  row). Each rank then sums the 4 ranks' partials of all 4096 columns
  itself, so the post-expert norm and the combined row need no exchange
  between ranks (:mod:`.moe_tail`): two fabric round trips traded for
  four times ex2's puts.

Slot ``l < 8`` is always row 0's pick ``l``, so an ex1 task issues its
first slot's weights from the route, before the slot table exists. ex2
issues its first slot after the slot table: half its lanes start past slot
8, and its intermediates arrive well after the table.
Each task then streams its lane's slots as one sequence of K steps
(:func:`.mxgemv.issue_step`), so the ring does not drain at a slot's
hand-offs. A lane's slot experts stay in registers and its row picks in
LDS, so no global load sits between two slots.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4.quantize import (
    mxfp4_codes_gfx1250,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import gemv, mailbox, mxgemv, trace
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.dims import (
    INTER,
    POOLED,
    PRE_EPS,
    WORLD,
)

TOP_K = gl.constexpr(8)
LANES = gl.constexpr(8)  # slot lanes: the tasks of a column block
BLOCK_N = gl.constexpr(128)
W13_N = gl.constexpr(2 * INTER)  # interleaved gate / up columns
NB1 = gl.constexpr(W13_N // BLOCK_N)  # 16
KSPLIT = gl.constexpr(2)
K_HALF = gl.constexpr(POOLED // KSPLIT)
BK = gl.constexpr(512)
EX1_STEPS = gl.constexpr(K_HALF // BK)  # 4
EX2_STEPS = gl.constexpr(INTER // BK)  # 2
EX1_BUFFERS = gl.constexpr(4)
EX2_BUFFERS = gl.constexpr(3)
# ex2 runs twice ex1's lanes on blocks twice as wide: the same 256 tasks,
# half the slots in series a lane.
EX2_LANES = gl.constexpr(2 * LANES)
EX2_N = gl.constexpr(2 * BLOCK_N)
NB2 = gl.constexpr(POOLED // EX2_N)  # 16
EX1_TASKS = gl.constexpr(LANES * NB1 * KSPLIT)
EX2_TASKS = gl.constexpr(EX2_LANES * NB2)
MAX_ROWS = gl.constexpr(16)
# The slot table: a word a slot, then [slot][row] row picks.
SLT_PICKS = gl.constexpr(128)
SLT_WORDS = gl.constexpr(128 + 128 * 16)
# A row's half of xq: 256 words of E2M1 bytes, then 16 of E8M0 scales.
XQ_HALF_WORDS = gl.constexpr(K_HALF // 8 + K_HALF // 128)
# A pick's intermediate in h1: 128 pairs of E2M1 words, then a pair a
# column block holding its two scale bytes.
H1_PAIRS = gl.constexpr(INTER // 8 + NB1)

PEERS = ("rr",)


def regions() -> tuple[tuple[str, int], ...]:
    k = int(TOP_K)
    return (
        ("slt", int(SLT_WORDS) // 2),  # words, row 0 only
        ("sltf", 1),
        ("xq", int(KSPLIT) * int(XQ_HALF_WORDS) // 2),  # words
        ("xqf", int(KSPLIT)),
        ("p1", k * int(NB1) * int(BLOCK_N)),  # FP32 [pick][block][column]
        ("h1", k * int(H1_PAIRS)),
        # BF16 pairs [source rank][pick][column]
        ("rr", int(WORLD) * k * int(POOLED) // 2),
    )


def stages(bases: dict[str, int], rows: int) -> tuple[Stage, ...]:
    """slt, xq, ex1 and ex2 of ``rows`` token rows, placed by ``bases``."""
    if not 1 <= rows <= int(MAX_ROWS):
        raise ValueError(f"rows: 1 to {int(MAX_ROWS)}, got {rows}")
    slt, xq, ex1, ex2 = placement(bases, ("slt", "xq", "ex1", "ex2"))
    return (
        Stage("slt", 1, slt, reads=("route",), writes=("slt", "sltf")),
        Stage("xq", int(KSPLIT) * rows, xq, reads=("cg",), writes=("xq", "xqf")),
        # Half-1 tasks read the p1 of half-0 tasks of the same stage.
        Stage(
            "ex1",
            int(EX1_TASKS),
            ex1,
            reads=("slt", "sltf", "xq", "xqf"),
            writes=("p1", "h1"),
        ),
        Stage(
            "ex2",
            int(EX2_TASKS),
            ex2,
            reads=("route", "slt", "sltf", "h1"),
            writes=("rr",),
        ),
    )


@gluon.jit
def _bytes(words):
    """uint8 ``[R, 4 n]`` of int32 ``words [R, n]``, little-endian."""
    b0 = (words & 255).to(gl.uint8)
    b1 = ((words >> 8) & 255).to(gl.uint8)
    b2 = ((words >> 16) & 255).to(gl.uint8)
    b3 = ((words >> 24) & 255).to(gl.uint8)
    v = gl.join(gl.join(b0, b2), gl.join(b1, b3))
    return gl.reshape(v, [words.shape[0], words.shape[1] * 4])


@gluon.constexpr_function
def _word_bytes_layout(n, num_warps):
    """``[R, 4 n]`` bytes, a word's 4 bytes a thread."""
    t = min(32, n)
    return gl.BlockedLayout([1, 4], [32 // t, t], [num_warps, 1], [1, 0])


@gluon.jit
def _words(packed):
    """int32 ``[R, n]`` of uint8 ``packed [R, 4 n]``, little-endian."""
    N: gl.constexpr = packed.shape[1] // 4
    b = gl.convert_layout(packed, _word_bytes_layout(N, gl.num_warps()))
    v = gl.reshape(b.to(gl.int32), [packed.shape[0], N, 2, 2])
    lo, hi = gl.split(v)
    lo, hi = gl.split(lo | (hi << 8))
    return lo | (hi << 16)


@gluon.jit
def slot_table_stage(mb, STAGE: gl.constexpr):
    """The launch's slots, once, in ``slt`` under flag ``sltf``."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NP: gl.constexpr = RP * TOP_K
    nw: gl.constexpr = gl.num_warps()
    # [pick p, pick q]: a pick p a thread along axis 0, every pick q in each
    # thread along axis 1.
    L2: gl.constexpr = gl.BlockedLayout([1, NP], [32, 1], [nw, 1], [1, 0])
    lanes: gl.constexpr = mailbox.lane_layout(nw)
    pk = gl.arange(0, NP, lanes)
    # Rows past the launch's repeat its last row: they own nothing.
    ids = mb.poll("route", mb.row_offset(gl.minimum(pk // TOP_K, R - 1)) + pk % TOP_K)
    mb.stamp(STAGE, trace.READY)
    p = gl.arange(0, NP, gl.SliceLayout(1, L2))[:, None]
    q = gl.arange(0, NP, gl.SliceLayout(0, L2))[None, :]
    mine = gl.convert_layout(ids, gl.SliceLayout(1, L2))[:, None]
    all_ids = gl.convert_layout(ids, gl.SliceLayout(0, L2))[None, :]
    same = all_ids == mine
    # A pick owns its expert unless an earlier row picked it (a row's picks
    # are distinct).
    seen = same & (q // TOP_K < p // TOP_K)
    owner = gl.convert_layout(1 - gl.max(seen.to(gl.int32), axis=1), lanes)
    slot = gl.cumsum(owner, axis=0) - owner
    count = gl.sum(owner, axis=0)
    # Each pick's row picks: for row r, the pick of r that chose the same
    # expert (or -1).
    k = gl.where(same, q % TOP_K, -1)
    table = gl.max(gl.reshape(k, [NP, RP, TOP_K]), axis=2)
    mb.stamp(STAGE, trace.COMPUTED)
    mb.store_words("slt", slot, ids | (count << 16), mask=owner != 0)
    tl: gl.constexpr = table.type.layout
    t_owner = gl.convert_layout(owner, gl.SliceLayout(1, tl))[:, None]
    t_slot = gl.convert_layout(slot, gl.SliceLayout(1, tl))[:, None]
    tr = gl.arange(0, RP, gl.SliceLayout(0, tl))[None, :]
    mb.store_words(
        "slt",
        SLT_PICKS + t_slot * MAX_ROWS + tr,
        gl.where(tr < R, table, -1),
        mask=(t_owner != 0) & (tr >= 0),
    )
    mb.raise_flag("sltf", 0)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _poll_slots(mb):
    """Wait for the slot table and meet at a barrier."""
    lanes = gl.arange(0, 32 * gl.num_warps(), mailbox.lane_layout(gl.num_warps()))
    mb.poll_flags("sltf", lanes * 0)
    gemv.lds_barrier()


@gluon.jit
def _first_expert(mb, lane):
    """The expert of slot ``lane`` (< 8): row 0's pick ``lane``, read from
    the route, so a task issues its first weights before the slot table."""
    lanes = gl.arange(0, 32 * gl.num_warps(), mailbox.lane_layout(gl.num_warps()))
    return gl.max(mb.poll("route", lanes * 0 + lane), axis=0)


@gluon.constexpr_function
def _lane_layout(num_warps):
    """A lane's 16 slots, all of them in every thread."""
    return gl.BlockedLayout([16], [32], [num_warps], [0])


@gluon.jit
def _picks_buffer():
    """LDS ``[slot, row]`` row picks of a lane's slots."""
    return gl.allocate_shared_memory(
        gl.int32,
        [16, MAX_ROWS],
        # A 1-D layout: the buffer is read a slot's row at a time.
        gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0]),
    )


@gluon.jit
def _lane_table(mb, lane, picks_smem, LANES_: gl.constexpr):
    """After :func:`_poll_slots`: the experts of lane ``lane``'s slots
    ``lane + LANES_ j`` (``[16]``, every thread holds all) and the slot
    count; their row picks go to ``picks_smem``. Entries past the lane's
    slots are stale, and nothing reads them."""
    nw: gl.constexpr = gl.num_warps()
    SLOTS: gl.constexpr = SLT_PICKS // LANES_  # a lane's slots at most
    j = gl.arange(0, 16, _lane_layout(nw))
    words = mb.load_words("slt", lane + gl.minimum(j, SLOTS - 1) * LANES_)
    # Slot 0 always exists and carries the count (a slot past the count
    # holds a stale word).
    count = gl.max(mb.load_words("slt", j * 0), axis=0) >> 16
    rl: gl.constexpr = mailbox.lane_layout(nw)
    rr = gl.arange(0, MAX_ROWS, rl)
    for jj in gl.static_range(SLOTS):
        picks_smem.index(jj).store(
            mb.load_words("slt", SLT_PICKS + (lane + jj * LANES_) * MAX_ROWS + rr)
        )
    return words & 0xFFFF, count


@gluon.jit
def _expert_of(experts, j):
    """The expert of the lane's slot ``j`` (from :func:`_lane_table`)."""
    i = gl.arange(0, 16, experts.type.layout)
    return gl.sum(gl.where(i == j, experts, 0), axis=0)


@gluon.jit
def _lane_slots(count, lane, LANES_: gl.constexpr):
    """The slots of lane ``lane`` of ``LANES_`` among ``count``."""
    return gl.maximum(count - lane + LANES_ - 1, 0) // LANES_


@gluon.jit
def _picked_rows(mb, picks_smem, j, layout: gl.constexpr):
    """For the lane's slot ``j``, in 1-D ``layout`` (16 rows): each row's
    pick of the slot's expert (-1 if none, or past the launch's rows), and
    the row and pick to poll in its place: a row that did not pick the
    expert polls the first row that did (one always did) and ignores it."""
    R: gl.constexpr = schedule.rows(mb.plan)
    r = gl.arange(0, MAX_ROWS, layout)
    k = gl.where(r < R, picks_smem.index(j).load(layout), -1)
    first = gl.min(gl.where(k >= 0, r, MAX_ROWS), axis=0)
    first_k = gl.max(gl.where(r == first, k, -1), axis=0)
    return k, gl.where(k >= 0, r, first), gl.where(k >= 0, k, first_k)


@gluon.jit
def _rows_of(x, layout: gl.constexpr):
    """``[16, 1]`` of the 1-D per-row ``x`` in 2-D ``layout``'s rows."""
    return gl.convert_layout(x, gl.SliceLayout(1, layout))[:, None]


@gluon.jit
def _expert_descriptors(
    w, s, e, N, K, stride_we, stride_wn, stride_se, stride_sn, BN: gl.constexpr
):
    return mxgemv.weight_descriptors(
        w + e.to(gl.int64) * stride_we,
        s + e.to(gl.int64) * stride_se,
        N,
        K,
        stride_wn,
        stride_sn,
        BN,
        BK,
    )


@gluon.jit
def xq_stage(mb, task, pre_gain, STAGE: gl.constexpr):
    """xq task ``task``: K half ``task % 2`` of row ``task // 2``.

    Args:
        pre_gain: The pre-expert RMS norm gain, FP32 ``[4096]``.
    """
    mb.stamp(STAGE, trace.START)
    row = task // KSPLIT
    half = task % KSPLIT
    nw: gl.constexpr = gl.num_warps()
    G: gl.constexpr = K_HALF // 32  # MXFP4 blocks of a half
    # [block, pair]: a block's 16 pairs over two threads.
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [nw, 1], [1, 0])
    g = gl.arange(0, G, gl.SliceLayout(1, pl))[:, None]
    j = gl.arange(0, 16, gl.SliceLayout(0, pl))[None, :]
    mine = half * (K_HALF // 2) + g * 16 + j
    other = (1 - half) * (K_HALF // 2) + g * 16 + j
    vl: gl.constexpr = gl.BlockedLayout([1, 16], [16, 2], [nw, 1], [1, 0])
    gk = gl.arange(0, G, gl.SliceLayout(1, vl))[:, None]
    vk = gl.arange(0, 32, gl.SliceLayout(0, vl))[None, :]
    gain = gl.load(pre_gain + half * K_HALF + gk * 32 + vk)
    base = mb.row_offset(row)
    got, got2 = mb.poll_many(("cg", "cg"), (base + mine, base + other))
    mb.stamp(STAGE, trace.READY)
    lo = (got << 16).to(gl.float32, bitcast=True)
    hi = (got & -65536).to(gl.float32, bitcast=True)
    lo2 = (got2 << 16).to(gl.float32, bitcast=True)
    hi2 = (got2 & -65536).to(gl.float32, bitcast=True)
    ss = gl.sum(gl.sum(lo * lo + hi * hi, axis=1), axis=0) + gl.sum(
        gl.sum(lo2 * lo2 + hi2 * hi2, axis=1), axis=0
    )
    inv = gl.rsqrt(ss / POOLED + PRE_EPS)
    x = gl.convert_layout(gl.reshape(gl.join(lo, hi), [G, 32]), vl)
    x = (x * inv * gain).to(gl.bfloat16).to(gl.float32)
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 16], [16, 1, 2], [nw, 1, 1], [2, 1, 0])
    packed, scales = mxfp4_codes_gfx1250(
        gl.convert_layout(gl.reshape(x, [G, 1, 32]), l3)
    )
    words = _words(gl.reshape(packed, [G, 16]))  # [G, 4]
    wl: gl.constexpr = words.type.layout
    wg = gl.arange(0, G, gl.SliceLayout(1, wl))[:, None]
    ww = gl.arange(0, 4, gl.SliceLayout(0, wl))[None, :]
    at = 2 * base + half * XQ_HALF_WORDS
    mb.stamp(STAGE, trace.COMPUTED)
    mb.store_words("xq", at + wg * 4 + ww, words)
    sw = _words(gl.reshape(scales, [G // 16, 16]))  # [G / 16, 4]
    sl: gl.constexpr = sw.type.layout
    sg = gl.arange(0, G // 16, gl.SliceLayout(1, sl))[:, None]
    sj = gl.arange(0, 4, gl.SliceLayout(0, sl))[None, :]
    mb.store_words("xq", at + G * 4 + sg * 4 + sj, sw)
    mb.raise_flag("xqf", base + half)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _load_xq(mb, x_smem, xs_smem, half):
    """Every row's K half ``half`` of xq into the A buffers (zeros past the
    launch's rows). The caller polled xqf and met at a barrier."""
    R: gl.constexpr = schedule.rows(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [nw, 1], [1, 0])
    r = gl.arange(0, 16, gl.SliceLayout(1, wl))[:, None]
    c = gl.arange(0, BK // 8, gl.SliceLayout(0, wl))[None, :]
    sl: gl.constexpr = gl.BlockedLayout([1, 1], [8, 4], [nw, 1], [1, 0])
    rs = gl.arange(0, 16, gl.SliceLayout(1, sl))[:, None]
    cs = gl.arange(0, BK // 128, gl.SliceLayout(0, sl))[None, :]
    at = 2 * mb.row_offset(gl.minimum(r, R - 1)) + half * XQ_HALF_WORDS
    ats = 2 * mb.row_offset(gl.minimum(rs, R - 1)) + half * XQ_HALF_WORDS
    for t in gl.static_range(EX1_STEPS):
        w = gl.where(r < R, mb.load_words("xq", at + t * (BK // 8) + c), 0)
        x_smem.index(t).store(_bytes(w))
        s = mb.load_words("xq", ats + K_HALF // 8 + t * (BK // 128) + cs)
        xs_smem.index(t).store(_bytes(gl.where(rs < R, s, 0)))


@gluon.jit
def ex1_stage(
    mb,
    task,
    w13,
    s13,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    STAGE: gl.constexpr,
):
    """ex1 task ``task``: lane ``task // 32``, column block ``task // 2 %
    16``, K half ``task % 2``, over the lane's slots in one weight stream.

    Args:
        w13, s13: The regular path's gfx1250 w13 bytes and scales (expert
            stride ``stride_we`` / ``stride_se``, row stride ``stride_wn`` /
            ``stride_sn``).
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    STEPS: gl.constexpr = EX1_STEPS
    BUFFERS: gl.constexpr = EX1_BUFFERS
    AHEAD: gl.constexpr = mxgemv.in_flight(BUFFERS, STEPS)
    lane = task // (NB1 * KSPLIT)
    blk = task // KSPLIT % NB1
    half = task % KSPLIT
    n0 = blk * BLOCK_N
    k0 = half * K_HALF
    w_desc, s_desc = _expert_descriptors(
        w13,
        s13,
        _first_expert(mb, lane),
        W13_N,
        POOLED,
        stride_we,
        stride_wn,
        stride_se,
        stride_sn,
        BLOCK_N,
    )
    w_ring, s_ring = mxgemv.rings(BLOCK_N, BK, BUFFERS)
    mxgemv.prefetch(w_desc, s_desc, w_ring, s_ring, n0, k0, STEPS)
    picks_smem = _picks_buffer()
    _poll_slots(mb)
    experts, count = _lane_table(mb, lane, picks_smem, LANES)
    lanes = gl.arange(0, 32 * nw, mailbox.lane_layout(nw))
    mb.poll_flags("xqf", mb.row_offset(gl.minimum(lanes, R - 1)) + half)
    gemv.lds_barrier()
    mb.stamp(STAGE, trace.READY)
    x_smem, xs_smem = mxgemv.row_buffers(BK, STEPS)
    _load_xq(mb, x_smem, xs_smem, half)
    total = _lane_slots(count, lane, LANES) * STEPS
    rl: gl.constexpr = gl.SliceLayout(1, mxgemv.acc_layout(nw, BLOCK_N))
    acc = mxgemv.zeros(w_ring)
    for g in range(total):
        mxgemv.wait_step(gl.minimum(total - 1 - g, AHEAD - 1), AHEAD)
        ahead = g + AHEAD
        if ahead < total:
            w_desc, s_desc = _expert_descriptors(
                w13,
                s13,
                _expert_of(experts, ahead // STEPS),
                W13_N,
                POOLED,
                stride_we,
                stride_wn,
                stride_se,
                stride_sn,
                BLOCK_N,
            )
            mxgemv.issue_step(
                w_desc,
                s_desc,
                w_ring,
                s_ring,
                n0,
                k0 + ahead % STEPS * BK,
                ahead % BUFFERS,
            )
        t = g % STEPS
        acc = mxgemv.mma_step(acc, x_smem, xs_smem, w_ring, s_ring, t, g % BUFFERS)
        if t == STEPS - 1:
            k, pr, pk = _picked_rows(mb, picks_smem, g // STEPS, rl)
            r, c = mxgemv.result_indices(acc)
            at = mb.row_offset(pr[:, None]) + (pk[:, None] * NB1 + blk) * BLOCK_N
            if half == 0:
                mb.put(
                    "p1",
                    at + c[None, :],
                    acc.to(gl.int32, bitcast=True),
                    mask=(k[:, None] >= 0) & (c[None, :] >= 0),
                )
            else:
                part = mb.poll("p1", at + c[None, :]).to(gl.float32, bitcast=True)
                _put_h1(mb, part + acc, k, pr, blk)
            acc = mxgemv.zeros(w_ring)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _put_h1(mb, total, k, pr, blk):
    """SwiGLU of the summed interleaved gate / up columns ``total [16,
    128]`` (half 0's partial first), rounded to BF16 and quantized, into
    ``h1`` of the rows that picked the slot (``k``, ``pr``: from
    :func:`_picked_rows`)."""
    nw: gl.constexpr = gl.num_warps()
    # [row, intermediate, gate / up]: a thread holds both of its values.
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 2], [1, 32, 1], [nw, 1, 1], [2, 1, 0])
    v = gl.convert_layout(gl.reshape(total, [16, BLOCK_N // 2, 2]), l3)
    gate, up = gl.split(v)
    h = (gate / (1.0 + gl.exp(-gate)) * up).to(gl.bfloat16).to(gl.float32)
    ql: gl.constexpr = gl.BlockedLayout([1, 2, 4], [4, 1, 8], [nw, 1, 1], [2, 1, 0])
    packed, scales = mxfp4_codes_gfx1250(
        gl.convert_layout(gl.reshape(h, [16, 2, 32]), ql)
    )
    words = _words(gl.reshape(packed, [16, 32]))  # [16, 8]
    wl: gl.constexpr = words.type.layout
    wc = gl.arange(0, 8, gl.SliceLayout(0, wl))[None, :]
    kw = _rows_of(k, wl)
    mb.put(
        "h1",
        mb.row_offset(_rows_of(pr, wl)) + kw * H1_PAIRS + blk * 8 + wc,
        words,
        mask=(kw >= 0) & (wc >= 0),
    )
    s0, s1 = gl.split(scales.to(gl.int32))
    sword = s0 | (s1 << 8)
    sl: gl.constexpr = sword.type.layout
    ks = gl.convert_layout(k, sl)
    mb.put(
        "h1",
        mb.row_offset(gl.convert_layout(pr, sl)) + ks * H1_PAIRS + INTER // 8 + blk,
        sword,
        mask=ks >= 0,
    )


@gluon.jit
def _scale_bytes(pairs):
    """uint8 ``[16, 2 n]`` of the two low bytes of each of ``pairs [16, n]``."""
    v = gl.join((pairs & 255).to(gl.uint8), ((pairs >> 8) & 255).to(gl.uint8))
    return gl.reshape(v, [pairs.shape[0], pairs.shape[1] * 2])


@gluon.jit
def _gather_h1(mb, picks_smem, j, x_smem, xs_smem):
    """Poll every row's intermediate of the lane's slot ``j`` (from ``h1``)
    into the A buffers, zeros for rows that did not pick its expert."""
    nw: gl.constexpr = gl.num_warps()
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [nw, 1], [1, 0])
    sl: gl.constexpr = gl.BlockedLayout([1, 2], [8, 4], [nw, 1], [1, 0])
    k, pr, pk = _picked_rows(mb, picks_smem, j, gl.SliceLayout(1, wl))
    at = mb.row_offset(pr[:, None]) + pk[:, None] * H1_PAIRS
    c = gl.arange(0, BK // 8, gl.SliceLayout(0, wl))[None, :]
    ks = _rows_of(k, sl)
    ats = mb.row_offset(_rows_of(pr, sl)) + _rows_of(pk, sl) * H1_PAIRS
    cs = gl.arange(0, BK // 64, gl.SliceLayout(0, sl))[None, :]
    gl.static_assert(EX2_STEPS == 2, "two K steps a slot")
    w0, w1, s0, s1 = mb.poll_many(
        ("h1", "h1", "h1", "h1"),
        (
            at + c,
            at + BK // 8 + c,
            ats + INTER // 8 + cs,
            ats + INTER // 8 + BK // 64 + cs,
        ),
    )
    live = k[:, None] >= 0
    x_smem.index(0).store(_bytes(gl.where(live, w0, 0)))
    x_smem.index(1).store(_bytes(gl.where(live, w1, 0)))
    # A scale pair holds a column block's two scale bytes.
    xs_smem.index(0).store(_scale_bytes(gl.where(ks >= 0, s0, 0)))
    xs_smem.index(1).store(_scale_bytes(gl.where(ks >= 0, s1, 0)))


@gluon.jit
def ex2_stage(
    mb,
    task,
    w2,
    s2,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    RANK: gl.constexpr,
    STAGE: gl.constexpr,
):
    """ex2 task ``task``: lane ``task // 16`` (of 16), output columns ``256
    (task % 16) ..``, over the lane's slots in one weight stream. The first
    slot's weights issue once the slot table names it: a lane past 8 has
    no slot known from the route alone, and ex2 waits for ex1's
    intermediates well after the table anyway.

    Args:
        w2, s2: The regular path's gfx1250 w2 bytes and scales (strides as
            in :func:`ex1_stage`).
    """
    mb.stamp(STAGE, trace.START)
    nw: gl.constexpr = gl.num_warps()
    STEPS: gl.constexpr = EX2_STEPS
    BUFFERS: gl.constexpr = EX2_BUFFERS
    AHEAD: gl.constexpr = mxgemv.in_flight(BUFFERS, STEPS)
    lane = task // NB2
    blk = task % NB2
    n0 = blk * EX2_N
    picks_smem = _picks_buffer()
    _poll_slots(mb)
    experts, count = _lane_table(mb, lane, picks_smem, EX2_LANES)
    total = _lane_slots(count, lane, EX2_LANES) * STEPS
    w_ring, s_ring = mxgemv.rings(EX2_N, BK, BUFFERS)
    if total > 0:
        w_desc, s_desc = _expert_descriptors(
            w2,
            s2,
            _expert_of(experts, 0),
            POOLED,
            INTER,
            stride_we,
            stride_wn,
            stride_se,
            stride_sn,
            EX2_N,
        )
        mxgemv.prefetch(w_desc, s_desc, w_ring, s_ring, n0, 0, STEPS)
    x_smem, xs_smem = mxgemv.row_buffers(BK, STEPS)
    ol: gl.constexpr = gl.BlockedLayout([1, 1, 2], [1, 32, 1], [nw, 1, 1], [2, 1, 0])
    acc = mxgemv.zeros(w_ring)
    for g in range(total):
        t = g % STEPS
        if t == 0:
            # Every wave is done with the previous slot's A buffers.
            gemv.lds_barrier()
            _gather_h1(mb, picks_smem, g // STEPS, x_smem, xs_smem)
            if g == 0:
                mb.stamp(STAGE, trace.READY)
        mxgemv.wait_step(gl.minimum(total - 1 - g, AHEAD - 1), AHEAD)
        ahead = g + AHEAD
        if ahead < total:
            w_desc, s_desc = _expert_descriptors(
                w2,
                s2,
                _expert_of(experts, ahead // STEPS),
                POOLED,
                INTER,
                stride_we,
                stride_wn,
                stride_se,
                stride_sn,
                EX2_N,
            )
            mxgemv.issue_step(
                w_desc, s_desc, w_ring, s_ring, n0, ahead % STEPS * BK, ahead % BUFFERS
            )
        acc = mxgemv.mma_step(acc, x_smem, xs_smem, w_ring, s_ring, t, g % BUFFERS)
        if t == STEPS - 1:
            v = gl.convert_layout(
                gl.reshape(acc.to(gl.bfloat16), [16, EX2_N // 2, 2]), ol
            )
            lo, hi = gl.split(v)
            word = (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
                hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
            )
            wl: gl.constexpr = word.type.layout
            k, _, _ = _picked_rows(mb, picks_smem, g // STEPS, gl.SliceLayout(1, wl))
            kw = k[:, None]
            rw = gl.arange(0, 16, gl.SliceLayout(1, wl))[:, None]
            cw = gl.arange(0, EX2_N // 2, gl.SliceLayout(0, wl))[None, :]
            at = (RANK * TOP_K + kw) * (POOLED // 2) + blk * (EX2_N // 2)
            for p in gl.static_range(WORLD):
                mb.put_peer(
                    "rr",
                    p,
                    mb.row_offset(rw) + at + cw,
                    word,
                    mask=(kw >= 0) & (cw >= 0),
                )
            acc = mxgemv.zeros(w_ring)
    mb.stamp(STAGE, trace.END)
