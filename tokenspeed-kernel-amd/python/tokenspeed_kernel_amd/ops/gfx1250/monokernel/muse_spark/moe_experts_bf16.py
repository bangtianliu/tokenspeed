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
"""BF16 experts of one Muse Spark rank (8 picks a row): the checkpoint's
layers 0 and 61, whose routed experts stay BF16.

The stages of :mod:`.moe_experts` with the regular path's BF16 expert
weights read in place (``w13 [E, 2 inter, 4096]``: an expert's gate rows,
then its up rows; ``w2 [E, 4096, inter]``) through :mod:`..bfgemv`, and the
same slot table (``slot_table_stage``), slot lanes and ``rr`` partials. An
expert's result is bit for bit the regular BF16 expert stages'
(``tokenspeed_kernel/ops/moe/_triton/bf16.py``) for the same BF16 input
rows: each output column is one chain of 16x16x32 BF16 WMMAs over the whole
K in K order, the intermediate is ``silu(gate) * up`` in the regular float
order rounded once to BF16, and the partial is rounded once to BF16.

* xq, a task a K half of a row: as :func:`.moe_experts.xq_stage` up to the
  pre-expert norm and gain, then publishes the half's BF16 values (2 a
  word) under one flag (``xqf``), in ``p1`` (see ``H1_AT``). No MXFP4 quantization.
* ex1, 256 tasks: lane ``l`` of ``ex1_lanes`` (32 at TP4, 64 at TP8), 128
  of the rank's ``inter`` intermediate columns: their gate rows and their up
  rows side by side (two TDM loads a step), over all of K. With 64 lanes a
  lane runs at most one slot at 8 rows (U <= 64), two at 16. No K halves:
  a slot's whole K chain runs in one task (a K split would add two partial
  sums, which the regular path does not). It puts the rows' BF16
  intermediates in ``p1`` from ``H1_AT`` (a pair holds two values).
* ex2, 256 tasks: lane ``l`` of 16, 256 of the 4096 output columns, as
  :func:`.moe_experts.ex2_stage`: a slot is ``256 / EX2_BN`` column blocks,
  each ``EX2_BN`` w2 rows over ``inter / 128`` K steps; the rows' BF16
  partials go to every rank's ``rr``. At ``EX2_BN`` 256 a wave owns 32
  columns, so the CTA reads a slot's rows 8 times rather than 16.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import bfgemv, gemv, icache, trace
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import dims, moe_experts
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.dims import (
    POOLED,
    PRE_EPS,
)

# The BF16 stages reuse the slot table and call _picked_rows with
# ROWS_IN_THREAD disabled, the measured layout for these experts.
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.moe_experts import (  # noqa: F401
    EX2_LANES,
    EX2_N,
    EX2_TASKS,
    K_HALF,
    KSPLIT,
    MAX_ROWS,
    NB2,
    TOP_K,
    _expert_of,
    _lane_slots,
    _lane_table,
    _lane_table_load,
    _lane_table_store,
    _picked_rows,
    _picks_buffer,
    _poll_slots,
    _rows_of,
    _xq_with_lane_table,
    slot_table_stage,
)

# A task's intermediate columns (ex1).
BLOCK_N = gl.constexpr(128)
EX1_TASKS = EX2_TASKS  # ex1 and ex2 share their CTAs (stages)
# ex1's K step: a [128, 64] BF16 tile of the gate rows and one of the up rows
# (16 KiB each). Four buffers keep three steps (96 KiB) in flight, and with
# the rows' [64, 16, 64] (128 KiB) the stage holds 256 KiB of LDS.
EX1_BK = gl.constexpr(64)
EX1_STEPS = gl.constexpr(POOLED // EX1_BK)  # 64
EX1_BUFFERS = gl.constexpr(4)
# ex2's K step: [EX2_BN, 128] BF16 of w2 (64 KiB at 256); a slot's column
# block is inter / 128 steps (4 at TP8), its 256 / EX2_BN blocks that many
# times. 128 keeps two 128-column halves of 16 columns a wave (32 KiB steps).
EX2_BN = gl.constexpr(256)
EX2_BK = gl.constexpr(128)


@gluon.constexpr_function
def ex2_buffers_of(bn: int) -> int:
    """ex2's ring: 4 of 32 KiB at 128 columns, 3 of 64 KiB at 256 (two
    steps, 128 KiB, in flight; with the rows' 32 KiB at TP4 the stage holds
    224 KiB of LDS)."""
    return 4 if bn == 128 else 3


EX2_BUFFERS = gl.constexpr(ex2_buffers_of(int(EX2_BN)))
# A row's half of xq: its K_HALF BF16 values, two a word.
XQ_HALF_WORDS = gl.constexpr(K_HALF // 2)
# These stages keep a row's xq values (words 0 ..) and its picks'
# intermediates (pairs H1_AT ..) in moe_experts' p1 region, which only the
# MXFP4 ex1 uses, and xq's flags in its xqf: every launch then lays out the
# same scratch (layer.layer_plan), and the MXFP4 builds keep their offsets.
H1_AT = gl.constexpr(KSPLIT * XQ_HALF_WORDS // 2)


@gluon.constexpr_function
def nb1_of(world: int) -> int:
    """ex1's column blocks: 8 at TP4, 4 at TP8."""
    return dims.inter_of(world) // int(BLOCK_N)


@gluon.constexpr_function
def ex1_lanes_of(world: int) -> int:
    """ex1's slot lanes: 32 at TP4, 64 at TP8."""
    return int(EX1_TASKS) // nb1_of(world)


@gluon.constexpr_function
def h1_pairs_of(world: int) -> int:
    """A pick's BF16 intermediate in p1 (from H1_AT): ``inter / 2`` pairs,
    two values a pair."""
    return dims.inter_of(world) // 2


@gluon.constexpr_function
def ex2_ksteps_of(world: int) -> int:
    """ex2's K steps of a column half: 4 at TP8, 8 at TP4."""
    return dims.inter_of(world) // int(EX2_BK)


@gluon.constexpr_function
def nb1(world):
    return nb1_of(world)


@gluon.constexpr_function
def ex1_lanes(world):
    return ex1_lanes_of(world)


@gluon.constexpr_function
def h1_pairs(world):
    return h1_pairs_of(world)


@gluon.constexpr_function
def ex2_ksteps(world):
    return ex2_ksteps_of(world)


def stages(bases: dict[str, int], rows: int, world: int) -> tuple[Stage, ...]:
    """slt, xq, ex1 and ex2 of ``rows`` token rows, placed by ``bases``."""
    if not 1 <= rows <= int(MAX_ROWS):
        raise ValueError(f"rows: 1 to {int(MAX_ROWS)}, got {rows}")
    slt, xq, ex1, ex2 = placement(bases, ("slt", "xq", "ex1", "ex2"))
    # ex2 reads the slot table without polling its flag: task t of ex2 runs
    # after task t of ex1 on the same CTA, which polled it (ex2_stage).
    if ex1 != ex2:
        raise ValueError(f"ex1 and ex2 must share their CTAs: bases {ex1}, {ex2}")
    if ex1_lanes_of(world) * nb1_of(world) != int(EX1_TASKS):
        raise ValueError(f"ex1's {int(EX1_TASKS)} tasks do not split at TP{world}")
    p1 = dict(moe_experts.regions(world))["p1"]
    if int(H1_AT) + int(TOP_K) * h1_pairs_of(world) > p1:
        raise ValueError(f"xq and h1 do not fit p1's {p1} pairs at TP{world}")
    return (
        Stage("slt", 1, slt, reads=("route",), writes=("slt", "sltf")),
        Stage("xq", int(KSPLIT) * rows, xq, reads=("cg",), writes=("p1", "xqf")),
        Stage(
            "ex1",
            int(EX1_TASKS),
            ex1,
            reads=("slt", "sltf", "p1", "xqf"),
            writes=("p1",),
        ),
        Stage(
            "ex2",
            int(EX2_TASKS),
            ex2,
            reads=("route", "slt", "sltf", "p1"),
            writes=("rr",),
        ),
    )


@gluon.jit
def _words_of_bf16(lo, hi):
    """Words of BF16 value pairs: ``lo`` in the low half (FP32 values that
    are BF16 already)."""
    lw = lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
    hw = hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
    return lw | hw


@gluon.jit
def _bf16_of_words(w):
    """BF16 ``[r, 2 n]`` of the value pairs in words ``w [r, n]`` (low half
    first)."""
    lo = (w << 16).to(gl.float32, bitcast=True).to(gl.bfloat16)
    hi = (w & -65536).to(gl.float32, bitcast=True).to(gl.bfloat16)
    v = gl.join(lo, hi)
    return gl.reshape(v, [w.shape[0], w.shape[1] * 2])


@gluon.jit
def xq_stage(mb, task, pre_gain, STAGE: gl.constexpr):
    """xq task ``task``: K half ``task % 2`` of row ``task // 2``, the
    normed BF16 values (:func:`.moe_experts.xq_stage`'s norm).

    Args:
        pre_gain: The pre-expert RMS norm gain, FP32 ``[4096]``.
    """
    mb.stamp(STAGE, trace.START)
    row = task // KSPLIT
    half = task % KSPLIT
    nw: gl.constexpr = gl.num_warps()
    G: gl.constexpr = K_HALF // 32
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [nw, 1], [1, 0])
    g = gl.arange(0, G, gl.SliceLayout(1, pl))[:, None]
    j = gl.arange(0, 16, gl.SliceLayout(0, pl))[None, :]
    mine = half * (K_HALF // 2) + g * 16 + j
    other = (1 - half) * (K_HALF // 2) + g * 16 + j
    vl: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [nw, 1], [1, 0])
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
    sq = gl.sum(
        gl.sum(gl.join(lo * lo + hi * hi, lo2 * lo2 + hi2 * hi2), axis=1), axis=0
    )
    mine_ss, other_ss = gl.split(sq)
    ss = mine_ss + other_ss
    inv = gl.rsqrt(ss / POOLED + PRE_EPS)
    pv: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [nw, 1], [1, 0])
    gv = gl.convert_layout(got, pv)
    lo = (gv << 16).to(gl.float32, bitcast=True)
    hi = (gv & -65536).to(gl.float32, bitcast=True)
    x = gl.convert_layout(gl.reshape(gl.join(lo, hi), [G, 32]), vl)
    x = (x * inv * gain).to(gl.bfloat16).to(gl.float32)
    # Value pairs (2 j, 2 j + 1) of each block into words, low half first.
    a, b = gl.split(gl.reshape(x, [G, 16, 2]))
    words = _words_of_bf16(a, b)  # [G, 16]
    wl: gl.constexpr = words.type.layout
    wg = gl.arange(0, G, gl.SliceLayout(1, wl))[:, None]
    ww = gl.arange(0, 16, gl.SliceLayout(0, wl))[None, :]
    mb.stamp(STAGE, trace.COMPUTED)
    mb.store_words("p1", 2 * base + half * XQ_HALF_WORDS + wg * 16 + ww, words)
    mb.raise_flag("xqf", base + half)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _load_xq(mb, x_smem):
    """Every row's whole xq into the A buffers (``EX1_STEPS`` steps of
    ``EX1_BK`` values; zeros past the launch's rows), a group of steps a
    round trip. The caller polled xqf and met at a barrier."""
    R: gl.constexpr = schedule.rows(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    GROUP: gl.constexpr = 8  # steps a round trip: 16 words a thread
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [nw, 1], [1, 0])
    r = gl.arange(0, 16, gl.SliceLayout(1, wl))[:, None]
    c = gl.arange(0, EX1_BK // 2, gl.SliceLayout(0, wl))[None, :]
    at = 2 * mb.row_offset(gl.minimum(r, R - 1))
    for t0 in gl.static_range(0, EX1_STEPS, GROUP):
        ws = ()
        for t in gl.static_range(GROUP):
            ws += (
                mb.load_words(
                    "p1", at + (t0 + t) * (EX1_BK // 2) + c, mask=(r < R) & (c >= 0)
                ),
            )
        for t in gl.static_range(GROUP):
            x_smem.index(t0 + t).store(_bf16_of_words(ws[t]))


@gluon.jit
def _ex1_issue(w13, experts, stride_we, g_ring, u_ring, n0, a, WORLD: gl.constexpr):
    """Issue the lane's step ``a`` (slot ``a // EX1_STEPS``, K step ``a %
    EX1_STEPS``): its gate tile and its up tile into buffers ``a %
    EX1_BUFFERS``."""
    INTER: gl.constexpr = dims.inter(WORLD)
    e = _expert_of(experts, a // EX1_STEPS).to(gl.int64)
    desc = bfgemv.weight_descriptor(
        w13 + e * stride_we, 2 * INTER, POOLED, POOLED, BLOCK_N, EX1_BK
    )
    k = a % EX1_STEPS * EX1_BK
    buf = a % EX1_BUFFERS
    bfgemv.issue_step(desc, g_ring, n0, k, buf)
    bfgemv.issue_step(desc, u_ring, INTER + n0, k, buf)


@gluon.jit
def _put_h1(mb, gate, up, k, pr, n0):
    """SwiGLU of the slot's gate and up sums ``[16, 128]`` in the regular
    float order (:func:`.bfgemv.silu_mul`), rounded to BF16, into ``p1`` of
    the rows that picked the slot (``k``, ``pr``: :func:`_picked_rows`)."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    H1_PAIRS: gl.constexpr = h1_pairs(WORLD)
    nw: gl.constexpr = gl.num_warps()
    h = bfgemv.silu_mul(gate, up).to(gl.bfloat16).to(gl.float32)
    # [row, column pair, 2]: a thread holds both values of its pair.
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 2], [1, 32, 1], [nw, 1, 1], [2, 1, 0])
    a, b = gl.split(gl.convert_layout(gl.reshape(h, [16, BLOCK_N // 2, 2]), l3))
    words = _words_of_bf16(a, b)  # [16, 64]
    wl: gl.constexpr = words.type.layout
    wc = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, wl))[None, :]
    kw = _rows_of(k, wl)
    mb.put(
        "p1",
        mb.row_offset(_rows_of(pr, wl)) + H1_AT + kw * H1_PAIRS + n0 // 2 + wc,
        words,
        mask=(kw >= 0) & (wc >= 0),
    )


@gluon.jit
def ex1_stage(mb, task, w13, stride_we, PREFETCH: gl.constexpr, STAGE: gl.constexpr):
    """ex1 task ``task``: lane ``task // nb1``, intermediate columns ``128
    (task % nb1) ..``, over the whole K of the lane's slots in one weight
    stream.

    Args:
        w13: The regular path's BF16 ``[E, 2 inter, 4096]`` (gate rows, then
            up rows; expert stride ``stride_we``, row stride 4096).
        PREFETCH: prefetch the loop's code at the loop (:func:`icache.ahead`).
            Only a kernel that calls :func:`icache.pad` may.
    """
    WORLD: gl.constexpr = schedule.world(mb.plan)
    NB1: gl.constexpr = nb1(WORLD)
    LANES_: gl.constexpr = ex1_lanes(WORLD)
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    AHEAD: gl.constexpr = EX1_BUFFERS - 1
    lane = task // NB1
    n0 = task % NB1 * BLOCK_N
    g_ring = bfgemv.ring(BLOCK_N, EX1_BK, EX1_BUFFERS)
    u_ring = bfgemv.ring(BLOCK_N, EX1_BK, EX1_BUFFERS)
    picks_smem = _picks_buffer()
    gl.static_assert(2 * MAX_ROWS <= 32, "xq flags: one a lane of one wave")
    fl: gl.constexpr = gl.BlockedLayout([1], [32], [nw], [0])
    f = gl.arange(0, 32, fl)
    _poll_slots(mb)
    words, count, picks = _lane_table_load(mb, lane, LANES_)
    if _xq_with_lane_table(R):
        mb.poll_flags("xqf", mb.row_offset(gl.minimum(f // 2, R - 1)) + f % 2)
        mb.stamp(STAGE, trace.READY)
    experts, count = _lane_table_store(words, count, picks, picks_smem, LANES_)
    total = _lane_slots(count, lane, LANES_) * EX1_STEPS
    gemv.lds_barrier()
    for a in gl.static_range(AHEAD):
        if a < total:
            _ex1_issue(w13, experts, stride_we, g_ring, u_ring, n0, a, WORLD)
    if not _xq_with_lane_table(R):
        mb.poll_flags("xqf", mb.row_offset(gl.minimum(f // 2, R - 1)) + f % 2)
        mb.stamp(STAGE, trace.READY)
    x_smem = bfgemv.row_buffer(EX1_BK, EX1_STEPS)
    _load_xq(mb, x_smem)
    rl: gl.constexpr = gl.SliceLayout(1, gemv.wmma_layout(nw))
    gate = bfgemv.zeros(g_ring)
    up = bfgemv.zeros(u_ring)
    if PREFETCH:
        icache.ahead()
    for g in range(total):
        # The rows' stores to x_smem are done before the first step's
        # barrier (wait_step meets the CTA).
        bfgemv.wait_step(gl.minimum(total - 1 - g, AHEAD - 1), AHEAD, 2)
        if g + AHEAD < total:
            _ex1_issue(w13, experts, stride_we, g_ring, u_ring, n0, g + AHEAD, WORLD)
        t = g % EX1_STEPS
        buf = g % EX1_BUFFERS
        gate = bfgemv.mma_step(gate, x_smem, g_ring, t, buf)
        up = bfgemv.mma_step(up, x_smem, u_ring, t, buf)
        if t == EX1_STEPS - 1:
            k, pr, _ = _picked_rows(mb, picks_smem, g // EX1_STEPS, rl, False)
            _put_h1(mb, gate, up, k, pr, n0)
            gate = bfgemv.zeros(g_ring)
            up = bfgemv.zeros(u_ring)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _gather_h1(mb, picks_smem, j, x_smem):
    """Poll every row's BF16 intermediate of the lane's slot ``j`` (from
    ``p1``) into the A buffers (``x_smem.index(s)``: K step ``s``), zeros
    for rows that did not pick its expert."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    H1_PAIRS: gl.constexpr = h1_pairs(WORLD)
    KS: gl.constexpr = ex2_ksteps(WORLD)
    nw: gl.constexpr = gl.num_warps()
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [nw, 1], [1, 0])
    k, pr, pk = _picked_rows(mb, picks_smem, j, gl.SliceLayout(1, wl), False)
    c = gl.arange(0, EX2_BK // 2, gl.SliceLayout(0, wl))[None, :]
    at = mb.row_offset(pr[:, None]) + H1_AT + pk[:, None] * H1_PAIRS + c
    # Every K step's pairs in one poll (one round trip).
    regions: gl.constexpr = ("p1",) * KS
    ats = ()
    for s in gl.static_range(KS):
        ats += (at + s * (EX2_BK // 2),)
    got = mb.poll_many(regions, ats)
    for s in gl.static_range(KS):
        x_smem.index(s).store(_bf16_of_words(gl.where(k[:, None] >= 0, got[s], 0)))


@gluon.jit
def _ex2_issue(w2, experts, stride_we, w_ring, n0, a, WORLD: gl.constexpr):
    """Issue the lane's step ``a``: K step ``a % KS`` of column block ``a //
    KS % B`` (``B = EX2_N / EX2_BN``) of slot ``a // (B KS)``, into ring
    buffer ``a % EX2_BUFFERS``."""
    INTER: gl.constexpr = dims.inter(WORLD)
    KS: gl.constexpr = ex2_ksteps(WORLD)
    B: gl.constexpr = EX2_N // EX2_BN
    e = _expert_of(experts, a // (B * KS)).to(gl.int64)
    desc = bfgemv.weight_descriptor(
        w2 + e * stride_we, POOLED, INTER, INTER, EX2_BN, EX2_BK
    )
    bfgemv.issue_step(
        desc, w_ring, n0 + a // KS % B * EX2_BN, a % KS * EX2_BK, a % EX2_BUFFERS
    )


@gluon.jit
def ex2_stage(mb, task, w2, stride_we, RANK: gl.constexpr, STAGE: gl.constexpr):
    """ex2 task ``task``: lane ``15 - task // 16`` (of 16), output columns
    ``256 (task % 16) ..``, over the lane's slots in one weight stream (lane
    order as :func:`.moe_experts.ex2_stage`).

    Args:
        w2: The regular path's BF16 ``[E, 4096, inter]`` (expert stride
            ``stride_we``, row stride ``inter``).
    """
    WORLD: gl.constexpr = schedule.world(mb.plan)
    KS: gl.constexpr = ex2_ksteps(WORLD)
    B: gl.constexpr = EX2_N // EX2_BN  # a slot's column blocks
    STEPS: gl.constexpr = B * KS  # a slot's steps
    mb.stamp(STAGE, trace.START)
    nw: gl.constexpr = gl.num_warps()
    AHEAD: gl.constexpr = EX2_BUFFERS - 1
    lane = EX2_LANES - 1 - task // NB2
    n0 = task % NB2 * EX2_N
    picks_smem = _picks_buffer()
    gemv.lds_barrier()
    experts, count = _lane_table(mb, lane, picks_smem, EX2_LANES)
    total = _lane_slots(count, lane, EX2_LANES) * STEPS
    w_ring = bfgemv.ring(EX2_BN, EX2_BK, EX2_BUFFERS)
    gemv.lds_barrier()
    for a in gl.static_range(AHEAD):
        if a < total:
            _ex2_issue(w2, experts, stride_we, w_ring, n0, a, WORLD)
    x_smem = bfgemv.row_buffer(EX2_BK, KS)
    ol: gl.constexpr = gl.BlockedLayout([1, 1, 2], [1, 32, 1], [nw, 1, 1], [2, 1, 0])
    acc = bfgemv.zeros(w_ring)
    for g in range(total):
        s = g % KS
        bfgemv.wait_step(gl.minimum(total - 1 - g, AHEAD - 1), AHEAD, 1)
        if g + AHEAD < total:
            _ex2_issue(w2, experts, stride_we, w_ring, n0, g + AHEAD, WORLD)
        if g % STEPS == 0:
            # After the issue, so the ring stays full while the gather
            # polls; wait_step's barrier: every wave is done with the
            # previous slot's rows.
            _gather_h1(mb, picks_smem, g // STEPS, x_smem)
            gemv.lds_barrier()
            if g == 0:
                mb.stamp(STAGE, trace.READY)
        acc = bfgemv.mma_step(acc, x_smem, w_ring, s, g % EX2_BUFFERS)
        if s == KS - 1:
            v = gl.convert_layout(
                gl.reshape(acc.to(gl.bfloat16), [16, EX2_BN // 2, 2]), ol
            )
            lo, hi = gl.split(v)
            word = (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
                hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
            )
            wl: gl.constexpr = word.type.layout
            k, _, _ = _picked_rows(
                mb, picks_smem, g // STEPS, gl.SliceLayout(1, wl), False
            )
            kw = k[:, None]
            rw = gl.arange(0, 16, gl.SliceLayout(1, wl))[:, None]
            cw = gl.arange(0, EX2_BN // 2, gl.SliceLayout(0, wl))[None, :]
            col = n0 + g // KS % B * EX2_BN
            at = (RANK * TOP_K + kw) * (POOLED // 2) + col // 2
            for p in gl.static_range(WORLD):
                mb.put_peer(
                    "rr",
                    dims.remote_first_peer(p, RANK, WORLD),
                    mb.row_offset(rw) + at + cw,
                    word,
                    mask=(kw >= 0) & (cw >= 0),
                )
            acc = bfgemv.zeros(w_ring)
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def planned(plan):
    """Whether ``plan``'s expert stages are these: their ex1 reads its rows
    from p1, the MXFP4 ex1 from xq."""
    return "xq" not in plan.plan.stage("ex1").reads


@gluon.jit
def experts_stages(mb, pre_exp_gain, expert_ops, RANK: gl.constexpr):
    """A layer launch's xq, ex1 and ex2 tasks of this CTA (``expert_ops``:
    the BF16 w13 and w2, then their expert strides)."""
    PLAN: gl.constexpr = mb.plan
    w13, w2, w13_we, w2_we = expert_ops
    task, active = schedule.stage_task(PLAN, "xq")
    if active:
        icache.ahead()
        xq_stage(mb, task, pre_exp_gain, "xq")
    task, active = schedule.stage_task(PLAN, "ex1")
    if active:
        icache.ahead()
        ex1_stage(mb, task, w13, w13_we, True, "ex1")
    task, active = schedule.stage_task(PLAN, "ex2")
    if active:
        icache.ahead()
        ex2_stage(mb, task, w2, w2_we, RANK, "ex2")
