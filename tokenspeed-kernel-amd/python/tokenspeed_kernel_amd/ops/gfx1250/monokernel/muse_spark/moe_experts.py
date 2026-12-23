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
"""MXFP4 experts of one Muse Spark rank (8 picks a row).

Every rank holds all 256 experts, each sharded over its intermediate
dimension: the rank's ``inter(world)`` of 4096 (1024 at TP4, 512 at TP8). The stages read the regular path's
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
* ex1, 256 tasks: lane ``l`` of ``ex1_lanes`` (16 at TP4, 32 at TP8), 128
  of the rank's ``2 inter`` interleaved gate / up columns (2048 at TP4,
  1024 at TP8), a K half (2048 values: 132 KiB of weights a slot). Half-0
  tasks put their FP32 sums (``p1``); half-1 tasks poll them, add their
  own (half 0 first), apply SwiGLU (``silu(gate) up``), round to BF16 and
  quantize the 64 intermediate values (two MXFP4 blocks), and put them in
  ``h1`` (8 words of E2M1 bytes and a pair of scale bytes a block). The
  half-1 task replaces gfx950's separate exr stage: it streams its half
  while half 0 streams the other, so the combine costs one hop either way.
* ex2, 256 tasks: lane ``l`` of 16 (slots ``l, l + 16, ...``; lanes in
  reverse CTA order, so the CTAs of ex1's busiest lanes run ex2's least
  busy ones), 256 of the
  4096 output columns over the rank's ``inter`` intermediate values (132
  KiB a slot at TP4, 66 KiB at TP8): at TP4 twice ex1's lanes, so a lane runs half as many slots in series,
  each with its poll, barrier and puts. A task polls the slot's
  rows' intermediates into LDS, runs the slot, rounds to BF16 and puts the
  rows' partials to every rank (``rr``: [source rank][pick][column] a
  row). A slot streams as two steps, a half of the columns each (128
  whole w2 rows, one contiguous 64 KiB), each over all of K.
  Each rank then sums the ``world`` ranks' partials of all 4096 columns
  itself, in rank order, so the post-expert norm and the combined row need
  no exchange between ranks (:mod:`.moe_tail`): two fabric round trips
  traded for ``world`` times ex2's puts.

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
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import (
    gemv,
    icache,
    mailbox,
    mxgemv,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import dims
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.dims import (
    EXPERTS,
    POOLED,
    PRE_EPS,
)

TOP_K = gl.constexpr(8)
LANES = gl.constexpr(8)  # slot lanes: the tasks of a column block
BLOCK_N = gl.constexpr(128)
KSPLIT = gl.constexpr(2)  # xq's K halves (one task streams both)
K_HALF = gl.constexpr(POOLED // KSPLIT)
# ex1's K step: 64 KiB of weights a step, so a slot takes half as many
# waits and barriers as at ex2's 512.
EX1_BK = gl.constexpr(1024)
EX1_STEPS = gl.constexpr(POOLED // EX1_BK)  # 4
EX1_BUFFERS = gl.constexpr(3)
# ex1 half 1 combines a slot after this step of the next slot.
COMBINE_STEP = gl.constexpr(EX1_STEPS // 2)
EX2_BUFFERS = gl.constexpr(4)
# ex2 runs twice ex1's lanes on blocks twice as wide: the same 256 tasks,
# half the slots in series a lane.
EX2_LANES = gl.constexpr(2 * LANES)
EX2_N = gl.constexpr(2 * BLOCK_N)
NB2 = gl.constexpr(POOLED // EX2_N)  # 16
# An ex2 step is half of the task's columns over all of K: 128 whole w2 rows
# (INTER / 2 = 512 bytes each), one contiguous 64 KiB, and one contiguous
# 4 KiB preshuffled scale row; ex1's step shape. A slot is its two halves.
EX2_BN = gl.constexpr(EX2_N // 2)
EX2_STEPS = gl.constexpr(EX2_N // EX2_BN)  # 2
EX2_TASKS = gl.constexpr(EX2_LANES * NB2)
# ex1 runs as many tasks as ex2 (they share CTAs: see stages), on whole K,
# so no K halves to combine across tasks: 16 lanes of 16 column blocks at
# TP4 (twice the route's lanes, half the slots in series a lane), 32 lanes
# of 8 at TP8, where a rank's intermediate halves (ex1_lanes).
EX1_TASKS = EX2_TASKS
MAX_ROWS = gl.constexpr(16)
# The slot table: a word a slot, then [slot][row] row picks.
SLT_PICKS = gl.constexpr(128)
SLT_WORDS = gl.constexpr(128 + 128 * 16)
# A row's half of xq: 256 words of E2M1 bytes, then 16 of E8M0 scales.
XQ_HALF_WORDS = gl.constexpr(K_HALF // 8 + K_HALF // 128)


@gluon.constexpr_function
def w13_n_of(world: int) -> int:
    """A rank's interleaved gate / up columns of an expert."""
    return 2 * dims.inter_of(world)


@gluon.constexpr_function
def nb1_of(world: int) -> int:
    """ex1's column blocks: 16 at TP4, 8 at TP8."""
    return w13_n_of(world) // int(BLOCK_N)


@gluon.constexpr_function
def ex1_lanes_of(world: int) -> int:
    """ex1's slot lanes: 16 at TP4, 32 at TP8."""
    return int(EX1_TASKS) // nb1_of(world)


@gluon.constexpr_function
def rem_at_of(world: int) -> int:
    """A lane's whole slots at most (picks entries 0 ..), then its remainder
    unit (entry ``rem_at``): 8 at TP4, 4 at TP8."""
    return int(SLT_PICKS) // ex1_lanes_of(world)


@gluon.constexpr_function
def h1_pairs_of(world: int) -> int:
    """A pick's intermediate in h1: ``inter / 8`` pairs of E2M1 words, then a
    pair a column block holding its two scale bytes."""
    return dims.inter_of(world) // 8 + nb1_of(world)


@gluon.constexpr_function
def w13_n(world):
    return w13_n_of(world)


@gluon.constexpr_function
def nb1(world):
    return nb1_of(world)


@gluon.constexpr_function
def ex1_lanes(world):
    return ex1_lanes_of(world)


@gluon.constexpr_function
def rem_at(world):
    return rem_at_of(world)


@gluon.constexpr_function
def h1_pairs(world):
    return h1_pairs_of(world)


PEERS = ("rr",)


def regions(world: int) -> tuple[tuple[str, int], ...]:
    k = int(TOP_K)
    NB1 = nb1_of(world)
    H1_PAIRS = h1_pairs_of(world)
    WORLD = dims.check_world(world)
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
    """The launch's slots, once, in ``slt`` under flag ``sltf``.

    A pick owns its expert unless an earlier row picked it (a row's picks
    are distinct); the owners in pick order are the slots. Three LDS tables
    over the experts and slots find them in a few passes over the picks (an
    all-pairs compare of the 128 picks of 16 rows took ~1.5 us): each
    expert's first row (an atomic min), each expert's slot (the owner's, an
    atomic max over -1), and each slot's row picks (an atomic max over -1:
    a row picks an expert at most once)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NP: gl.constexpr = RP * TOP_K
    nw: gl.constexpr = gl.num_warps()
    lanes: gl.constexpr = mailbox.lane_layout(nw)
    pk = gl.arange(0, NP, lanes)
    # Rows past the launch's repeat its last row: their picks own nothing
    # (the last row picked the same experts first) and fill no table cell.
    row = pk // TOP_K
    ids = mb.poll("route", mb.row_offset(gl.minimum(row, R - 1)) + pk % TOP_K)
    mb.stamp(STAGE, trace.READY)
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    first_row = gl.allocate_shared_memory(gl.int32, [EXPERTS], flat)
    expert_slot = gl.allocate_shared_memory(gl.int32, [EXPERTS], flat)
    slot_picks = gl.allocate_shared_memory(gl.int32, [NP * RP], flat)
    el: gl.constexpr = gl.BlockedLayout([1], [32], [nw], [0])
    first_row.store(gl.full([EXPERTS], RP, gl.int32, el))
    expert_slot.store(gl.full([EXPERTS], -1, gl.int32, el))
    sl: gl.constexpr = gl.BlockedLayout([1], [32], [nw], [0])
    slot_picks.store(gl.full([NP * RP], -1, gl.int32, sl))
    gemv.lds_barrier()
    first_row.atomic_scatter_min(row, ids, 0)
    gemv.lds_barrier()
    owner = (first_row.gather(ids, 0) == row).to(gl.int32)
    slot = gl.cumsum(owner, axis=0) - owner
    count = gl.sum(owner, axis=0)
    expert_slot.atomic_scatter_max(gl.where(owner != 0, slot, -1), ids, 0)
    gemv.lds_barrier()
    pick_slot = expert_slot.gather(ids, 0)
    slot_picks.atomic_scatter_max(
        gl.where(row < R, pk % TOP_K, -1), pick_slot * RP + row, 0
    )
    gemv.lds_barrier()
    mb.stamp(STAGE, trace.COMPUTED)
    mb.store_words("slt", slot, ids | (count << 16), mask=owner != 0)
    # Slot s's picks of every row r < RP (-1 past R), slots below count.
    tl: gl.constexpr = gl.BlockedLayout([1, RP], [32, 1], [nw, 1], [1, 0])
    table = slot_picks.reshape([NP, RP]).load(tl)
    ts = gl.arange(0, NP, gl.SliceLayout(1, tl))[:, None]
    tr = gl.arange(0, RP, gl.SliceLayout(0, tl))[None, :]
    mb.store_words(
        "slt",
        SLT_PICKS + ts * MAX_ROWS + tr,
        table,
        mask=(ts < count) & (tr >= 0),
    )
    mb.raise_flag("sltf", 0)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _poll_slots(mb):
    """Wait for the slot table (poll_flags meets at a barrier after it)."""
    one: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    mb.poll_flags("sltf", gl.zeros([32], gl.int32, one))


@gluon.constexpr_function
def _xq_with_lane_table(rows):
    """Whether ex1 polls the xq flags in the slot words' round trip (past
    8 rows, where slt and xq land together) rather than after its ring fill."""
    return rows > 8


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


@gluon.constexpr_function
def _picks_layout(slots, num_warps):
    """``[slots, 16]`` row picks: a row's picks of every slot in each
    thread, so a slot's row picks are a select within the thread."""
    return gl.BlockedLayout([slots, 1], [1, 32], [1, num_warps], [0, 1])


@gluon.constexpr_function
def _lane_max_slots(rows: int, lanes: int) -> int:
    """Maximum whole slots a lane can hold for ``rows`` rows (at most
    ``rows * TOP_K`` distinct experts), rounded up to a power of two for
    ``gl.BlockedLayout([slots, 1], ...)`` and capped at ``SLT_PICKS // lanes``."""
    need = (int(rows) * int(TOP_K) + int(lanes) - 1) // int(lanes)
    return min(1 << (need - 1).bit_length(), int(SLT_PICKS) // int(lanes))


@gluon.jit
def _lane_table_load(mb, lane, LANES_: gl.constexpr):
    """After :func:`_poll_slots`: issue the loads of lane ``lane``'s slot
    words, the slot count and the slots' row picks (one round trip; see
    :func:`_lane_table`). Returns ``(words, count, picks)`` for
    :func:`_lane_table_store`."""
    nw: gl.constexpr = gl.num_warps()
    R: gl.constexpr = schedule.rows(mb.plan)
    SLOTS: gl.constexpr = _lane_max_slots(R, LANES_)  # a lane's slots at most
    j = gl.arange(0, 16, _lane_layout(nw))
    words = mb.load_words("slt", lane + gl.minimum(j, SLOTS - 1) * LANES_)
    # Slot 0 always exists and carries the count (a slot past the count
    # holds a stale word).
    count = gl.max(mb.load_words("slt", j * 0), axis=0) >> 16
    # Every slot's row picks in one load (a load a slot would wait a round
    # trip each).
    pl: gl.constexpr = _picks_layout(SLOTS, nw)
    js = gl.arange(0, SLOTS, gl.SliceLayout(1, pl))[:, None]
    rr = gl.arange(0, MAX_ROWS, gl.SliceLayout(0, pl))[None, :]
    picks = mb.load_words("slt", SLT_PICKS + (lane + js * LANES_) * MAX_ROWS + rr)
    return words, count, picks


@gluon.jit
def _lane_table_store(words, count, picks, picks_smem, LANES_: gl.constexpr):
    """The second half of :func:`_lane_table`: the row picks of
    :func:`_lane_table_load` go to ``picks_smem``; returns the experts and
    the slot count."""
    nw: gl.constexpr = gl.num_warps()
    SLOTS: gl.constexpr = picks.shape[0]
    pl: gl.constexpr = _picks_layout(SLOTS, nw)
    js = gl.arange(0, SLOTS, gl.SliceLayout(1, pl))[:, None]
    for jj in gl.static_range(SLOTS):
        picks_smem.index(jj).store(gl.sum(gl.where(js == jj, picks, 0), axis=0))
    return words & 0xFFFF, count


@gluon.jit
def _lane_table(mb, lane, picks_smem, LANES_: gl.constexpr):
    """After :func:`_poll_slots`: the experts of lane ``lane``'s slots
    ``lane + LANES_ j`` (``[16]``, every thread holds all) and the slot
    count; their row picks go to ``picks_smem``. Entries past the lane's
    slots are stale, and nothing reads them."""
    words, count, picks = _lane_table_load(mb, lane, LANES_)
    return _lane_table_store(words, count, picks, picks_smem, LANES_)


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
def _picked_rows(mb, picks_smem, j, layout: gl.constexpr, ROWS_IN_THREAD: gl.constexpr):
    """For the lane's slot ``j``, in 1-D ``layout`` (16 rows): each row's
    pick of the slot's expert (-1 if none, or past the launch's rows), and
    the row and pick to poll in its place: a row that did not pick the
    expert polls the first row that did (one always did) and ignores it.

    ``ROWS_IN_THREAD``: find that first row from a copy of all 16 picks in
    every thread, which reduces them itself. Reducing over ``layout``,
    whose rows spread over the waves, goes through LDS with two barriers;
    the copy saves ~0.4 us of each slot's h1 gather, but measured ~1 us
    slower on full layers (8 rows), so only sliding layers take it
    (:func:`experts_stages`). Both give the same values."""
    R: gl.constexpr = schedule.rows(mb.plan)
    r = gl.arange(0, MAX_ROWS, layout)
    k = gl.where(r < R, picks_smem.index(j).load(layout), -1)
    if ROWS_IN_THREAD:
        nw: gl.constexpr = gl.num_warps()
        every: gl.constexpr = gl.BlockedLayout([MAX_ROWS], [32], [nw], [0])
        ra = gl.arange(0, MAX_ROWS, every)
        ka = gl.where(ra < R, picks_smem.index(j).load(every), -1)
        first = gl.min(gl.where(ka >= 0, ra, MAX_ROWS), axis=0)
        first_k = gl.max(gl.where(ra == first, ka, -1), axis=0)
    else:
        first = gl.min(gl.where(k >= 0, r, MAX_ROWS), axis=0)
        first_k = gl.max(gl.where(r == first, k, -1), axis=0)
    return k, gl.where(k >= 0, r, first), gl.where(k >= 0, k, first_k)


@gluon.jit
def _rows_of(x, layout: gl.constexpr):
    """``[16, 1]`` of the 1-D per-row ``x`` in 2-D ``layout``'s rows."""
    return gl.convert_layout(x, gl.SliceLayout(1, layout))[:, None]


@gluon.jit
def _expert_descriptors(
    w,
    s,
    e,
    N,
    K,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    BN: gl.constexpr,
    BK_: gl.constexpr,
):
    return mxgemv.weight_descriptors(
        w + e.to(gl.int64) * stride_we,
        s + e.to(gl.int64) * stride_se,
        N,
        K,
        stride_wn,
        stride_sn,
        BN,
        BK_,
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
    # Each of four threads polls four distinct pairs per block. This also
    # puts the result directly in the layout used for quantization.
    pv: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [nw, 1], [1, 0])
    g = gl.arange(0, G, gl.SliceLayout(1, pv))[:, None]
    j = gl.arange(0, 16, gl.SliceLayout(0, pv))[None, :]
    mine = half * (K_HALF // 2) + g * 16 + j
    other = (1 - half) * (K_HALF // 2) + g * 16 + j
    # [block, value]: a block's 32 values over 4 threads, 8 each, so the
    # packed bytes land in _words's layout.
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
    # Reproduce the original reduction. Within each block successive
    # levels combine adjacent pairs, groups of four, then the two halves.
    squares = gl.join(lo * lo + hi * hi, lo2 * lo2 + hi2 * hi2)
    pairs = gl.reshape(squares, [G, 2, 2, 2, 2, 2])
    groups2 = gl.sum(pairs, axis=4)
    groups4 = gl.sum(groups2, axis=3)
    halves = gl.sum(groups4, axis=2)
    blocks = gl.sum(halves, axis=1)
    # Restore 16 blocks per wave for the last reduction. Eight blocks per
    # wave would move the distance-8 add past the distance-32 and -16 adds.
    block_layout: gl.constexpr = gl.BlockedLayout([1, 2], [16, 2], [nw, 1], [1, 0])
    sq = gl.sum(gl.convert_layout(blocks, block_layout), axis=0)
    mine_ss, other_ss = gl.split(sq)
    ss = mine_ss + other_ss
    inv = gl.rsqrt(ss / POOLED + PRE_EPS)
    # ``got`` is already in ``pv`` (4 pairs/thread), so ``lo`` and ``hi`` join
    # directly into ``vl``'s 8 values/thread with no LDS convert_layout.
    x = gl.convert_layout(gl.reshape(gl.join(lo, hi), [G, 32]), vl)
    x = (x * inv * gain).to(gl.bfloat16).to(gl.float32)
    l3: gl.constexpr = gl.BlockedLayout([1, 1, 8], [8, 1, 4], [nw, 1, 1], [2, 1, 0])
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
    # A word of 4 blocks' scale bytes, little-endian: the 4 blocks sit in one
    # wave, so the word is a sum within the wave.
    sb = gl.reshape(scales, [G // 4, 4]).to(gl.int32)
    sbl: gl.constexpr = sb.type.layout
    sb4 = gl.arange(0, 4, gl.SliceLayout(0, sbl))[None, :]
    sw = gl.sum(sb << (8 * sb4), axis=1)  # [G / 4]
    si = gl.arange(0, G // 4, sw.type.layout)
    mb.store_words("xq", at + G * 4 + si, sw)
    mb.raise_flag("xqf", base + half)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _load_xq(mb, x_smem, xs_smem):
    """Load both K halves into the ex1 activation tiles.

    Each step reads one [16, 8] tile of packed scale words. For two to
    eight rows each wave also reads one row of packed activations.
    Up to eight rows only the flags of rows picked by this lane are ready.
    Other rows may be stale and feed only unused GEMV results.
    """
    HALF: gl.constexpr = EX1_STEPS // KSPLIT
    R: gl.constexpr = schedule.rows(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    narrow: gl.constexpr = (R > 1) & (R <= 8)
    if narrow:
        # A wave reads one row of values and eight lanes read a row of scales.
        wl: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [nw, 1], [1, 0])
        sl: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [nw, 1], [1, 0])
        rows: gl.constexpr = 8
        batch: gl.constexpr = EX1_STEPS
    else:
        wl: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [nw, 1], [1, 0])
        sl: gl.constexpr = gl.BlockedLayout([1, 1], [8, 4], [nw, 1], [1, 0])
        rows: gl.constexpr = 16
        batch: gl.constexpr = HALF
    r = gl.arange(0, rows, gl.SliceLayout(1, wl))[:, None]
    c = gl.arange(0, EX1_BK // 8, gl.SliceLayout(0, wl))[None, :]
    rs = gl.arange(0, 16, gl.SliceLayout(1, sl))[:, None]
    cs = gl.arange(0, EX1_BK // 128, gl.SliceLayout(0, sl))[None, :]
    base_at = 2 * mb.row_offset(gl.minimum(r, R - 1))
    base_ats = 2 * mb.row_offset(gl.minimum(rs, R - 1))
    for start in gl.static_range(0, EX1_STEPS, batch):
        # Issue all loads of this group before writing any step to LDS.
        ws = ()
        ss = ()
        for i in gl.static_range(batch):
            at = base_at + ((start + i) // HALF) * XQ_HALF_WORDS
            ats = base_ats + ((start + i) // HALF) * XQ_HALF_WORDS
            ws += (
                mb.load_words(
                    "xq", at + (i % HALF) * (EX1_BK // 8) + c, mask=(r < R) & (c >= 0)
                ),
            )
            ss += (
                mb.load_words(
                    "xq",
                    ats + K_HALF // 8 + (i % HALF) * (EX1_BK // 128) + cs,
                    mask=(rs < R) & (cs >= 0),
                ),
            )
        if narrow:
            zl: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [nw, 1], [1, 0])
            zero_hi = gl.zeros([8, EX1_BK // 2], gl.uint8, zl)
        for i in gl.static_range(batch):
            buf = x_smem.index(start + i)
            if narrow:
                buf.slice(0, 8).store(_bytes(ws[i]))
                buf.slice(8, 8).store(zero_hi)
            else:
                buf.store(_bytes(ws[i]))
            xs_smem.index(start + i).store(_bytes(ss[i]))


@gluon.jit
def _unit_start(whole, units, h):
    """The lane's first remainder step: K-half-0 lanes stream their unit
    first and K-half-1 lanes last, so half 0's sums are in ``p1`` long
    before half 1 polls them. Returns the first unit step and the first
    whole-slot step."""
    HALF: gl.constexpr = EX1_STEPS // KSPLIT
    if h == 0:
        return 0, units * HALF
    else:
        return whole, 0


@gluon.jit
def _ex1_source(a, whole, units, h, experts, WORLD: gl.constexpr):
    """Expert and K offset (values) of the lane's step ``a``: its whole
    slots' steps (``EX1_STEPS`` a slot over all of K) and its remainder
    unit's (:func:`_remainder_table`; ``HALF`` steps of K half ``h``),
    ordered by :func:`_unit_start`."""
    HALF: gl.constexpr = EX1_STEPS // KSPLIT
    u0, w0 = _unit_start(whole, units, h)
    if (a >= u0) & (a < u0 + units * HALF):
        e = _expert_of(experts, rem_at(WORLD))
        k = h * K_HALF + (a - u0) * EX1_BK
    else:
        e = _expert_of(experts, (a - w0) // EX1_STEPS)
        k = (a - w0) % EX1_STEPS * EX1_BK
    return e, k


@gluon.jit
def _ex1_issue(
    w13,
    s13,
    experts,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    w_ring,
    s_ring,
    n0,
    a,
    whole,
    units,
    h,
    WORLD: gl.constexpr,
):
    """Issue the lane's step ``a`` (:func:`_ex1_source`) into ring buffer
    ``a % EX1_BUFFERS``."""
    e, k = _ex1_source(a, whole, units, h, experts, WORLD)
    w_desc, s_desc = _expert_descriptors(
        w13,
        s13,
        e,
        w13_n(WORLD),
        POOLED,
        stride_we,
        stride_wn,
        stride_se,
        stride_sn,
        BLOCK_N,
        EX1_BK,
    )
    mxgemv.issue_step(w_desc, s_desc, w_ring, s_ring, n0, k, a % EX1_BUFFERS)


@gluon.jit
def _splits_remainder(count, WORLD: gl.constexpr):
    """Whether ex1 deals the last ``r = count % EX1_LANES`` slots as K
    halves (:func:`_remainder_table`): only for ``0 < r <= EX1_LANES / 2``,
    where each lane takes at most one half (2 steps) instead of some lanes
    a whole slot (4 steps). When ``r == 0`` there is no remainder slot to
    load; past ``EX1_LANES / 2`` some lane would take two halves, so the
    lanes keep whole slots."""
    EX1_LANES: gl.constexpr = ex1_lanes(WORLD)
    rem = count % EX1_LANES
    return (rem > 0) & (rem <= EX1_LANES // 2)


@gluon.jit
def _remainder_table(mb, lane, count, experts, picks_smem):
    """The lane's remainder unit (:func:`_splits_remainder`): unit ``lane``
    of the ``2 r`` is K half ``lane % 2`` of slot ``EX1_LANES F + lane //
    2`` (``F = count // EX1_LANES``). Puts its expert at ``REM_AT`` of
    ``experts`` and its row picks at ``picks_smem.index(REM_AT)``; returns
    the updated experts, whole slot count, unit count and remainder picks."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    EX1_LANES: gl.constexpr = ex1_lanes(WORLD)
    REM_AT: gl.constexpr = rem_at(WORLD)
    nw: gl.constexpr = gl.num_warps()
    F = count // EX1_LANES
    units = (lane < 2 * (count % EX1_LANES)).to(gl.int32)
    slot = gl.minimum(EX1_LANES * F + lane // 2, SLT_PICKS - 1)
    j = gl.arange(0, 16, _lane_layout(nw))
    words = mb.load_words("slt", j * 0 + slot)
    experts = gl.where(j == REM_AT, words & 0xFFFF, experts)
    rl: gl.constexpr = gl.SliceLayout(0, _picks_layout(1, nw))
    rr = gl.arange(0, MAX_ROWS, rl)
    rem_picks = mb.load_words("slt", SLT_PICKS + slot * MAX_ROWS + rr)
    picks_smem.index(REM_AT).store(rem_picks)
    return experts, F, units, rem_picks


@gluon.jit
def _remainder_end(
    mb, acc, picks_smem, h, blk, rl: gl.constexpr, ROWS_IN_THREAD: gl.constexpr
):
    """The end of the lane's remainder unit ``u`` (a K half ``h`` of a
    slot): half 0 puts its sums (``p1``) for the slot's half-1 task, which
    adds them to its own (half 0 first: the order of a whole slot's two
    accumulators) and puts the slot's ``h1``. The only cross-task exchange
    in ex1, and only for the remainder slots."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    NB1: gl.constexpr = nb1(WORLD)
    REM_AT: gl.constexpr = rem_at(WORLD)
    k, pr, pk = _picked_rows(mb, picks_smem, REM_AT, rl, ROWS_IN_THREAD)
    r, c = mxgemv.result_indices(acc)
    at = mb.row_offset(pr[:, None]) + (pk[:, None] * NB1 + blk) * BLOCK_N + c[None, :]
    if h == 0:
        mb.put(
            "p1",
            at,
            acc.to(gl.int32, bitcast=True),
            mask=(k[:, None] >= 0) & (c[None, :] >= 0),
        )
    else:
        part = mb.poll("p1", at).to(gl.float32, bitcast=True)
        _put_h1(mb, part + acc, k, pr, blk)


@gluon.jit
def _needed_rows_regs(picks, rem_picks, slots, units, R: gl.constexpr):
    """Bit ``r`` set if row ``r`` (< R) picked one of the lane's ``slots``
    whole slots or, with ``units``, its remainder slot, computed directly from
    the in-register ``picks`` and ``rem_picks`` (zero LDS reads)."""
    nw: gl.constexpr = gl.num_warps()
    SLOTS: gl.constexpr = picks.shape[0]
    pl: gl.constexpr = _picks_layout(SLOTS, nw)
    js = gl.arange(0, SLOTS, gl.SliceLayout(1, pl))[:, None]
    hit_w = gl.max(((picks >= 0) & (js < slots)).to(gl.int32), axis=0)
    hit = hit_w | gl.convert_layout(
        ((rem_picks >= 0) & (units > 0)).to(gl.int32), hit_w.type.layout
    )
    r = gl.arange(0, MAX_ROWS, hit.type.layout)
    hit = gl.where(r < R, hit, 0)
    return gl.sum(hit << r, axis=0)


@gluon.jit
def _needed_rows(
    picks_smem,
    slots,
    units,
    R: gl.constexpr,
    REM_AT_: gl.constexpr,
    WHOLE_SLOTS: gl.constexpr,
):
    """Bit ``r`` set if row ``r`` (< R) picked one of the lane's ``slots``
    whole slots or, with ``units``, its remainder slot (``picks_smem``)."""
    nw: gl.constexpr = gl.num_warps()
    every: gl.constexpr = gl.BlockedLayout([MAX_ROWS], [32], [nw], [0])
    r = gl.arange(0, MAX_ROWS, every)
    hit = gl.zeros([MAX_ROWS], gl.int32, every)
    for j in gl.static_range(WHOLE_SLOTS):
        k = picks_smem.index(j).load(every)
        hit = hit | ((k >= 0) & (j < slots)).to(gl.int32)
    k = picks_smem.index(REM_AT_).load(every)
    hit = hit | ((k >= 0) & (units > 0)).to(gl.int32)
    hit = gl.where(r < R, hit, 0)
    return gl.sum(hit << r, axis=0)


@gluon.jit
def _lowest_bit(x):
    """Index of the lowest set bit of a nonzero 16-bit ``x``."""
    i = gl.arange(0, 16, gl.BlockedLayout([16], [32], [gl.num_warps()], [0]))
    return gl.min(gl.where(((x >> i) & 1) != 0, i, 16), axis=0)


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
    PREFETCH: gl.constexpr,
    ROWS_IN_THREAD: gl.constexpr,
    STAGE: gl.constexpr,
):
    """ex1 task ``task``: lane ``task // 16``, column block ``task % 16``,
    over the whole K of the lane's slots in one weight stream, then its
    remainder units (:func:`_remainder_table`).

    Args:
        w13, s13: The regular path's gfx1250 w13 bytes and scales (expert
            stride ``stride_we`` / ``stride_se``, row stride ``stride_wn`` /
            ``stride_sn``).
        PREFETCH: prefetch the loop's code at the loop
            (:func:`icache.ahead`). Only a kernel that calls
            :func:`icache.pad` may: elsewhere the prefetch can reach past
            the code object and fault the launch.
        ROWS_IN_THREAD: as :func:`_picked_rows`.
    """
    WORLD: gl.constexpr = schedule.world(mb.plan)
    NB1: gl.constexpr = nb1(WORLD)
    EX1_LANES: gl.constexpr = ex1_lanes(WORLD)
    REM_AT_W: gl.constexpr = rem_at(WORLD)
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    STEPS: gl.constexpr = EX1_STEPS
    HALF: gl.constexpr = EX1_STEPS // KSPLIT  # a K half's steps
    AHEAD: gl.constexpr = EX1_BUFFERS - 1
    lane = task // NB1
    blk = task % NB1
    n0 = blk * BLOCK_N
    # A remainder unit's K half: even lanes take half 0, odd lanes half 1.
    h = lane % 2
    w_ring, s_ring = mxgemv.rings(BLOCK_N, EX1_BK, EX1_BUFFERS)
    picks_smem = _picks_buffer()
    # Each row's two K halves: 2 R <= 32 flags, one a lane of wave 0.
    gl.static_assert(2 * MAX_ROWS <= 32, "xq flags: one a lane of one wave")
    fl: gl.constexpr = gl.BlockedLayout([1], [32], [nw], [0])
    f = gl.arange(0, 32, fl)
    _poll_slots(mb)
    words, count, picks = _lane_table_load(mb, lane, EX1_LANES)
    if _xq_with_lane_table(R):
        # Past 8 rows slt and xq land together, and three serial round
        # trips under load (slt flag, slot words, xq flags) were ex1's
        # wait: the xq flags are polled in the slot words' round trip.
        mb.poll_flags("xqf", mb.row_offset(gl.minimum(f // 2, R - 1)) + f % 2)
        mb.stamp(STAGE, trace.READY)
    experts, count = _lane_table_store(words, count, picks, picks_smem, EX1_LANES)
    rl_rem: gl.constexpr = gl.SliceLayout(0, _picks_layout(1, nw))
    if _splits_remainder(count, WORLD):
        experts, slots, units, rem_picks = _remainder_table(
            mb, lane, count, experts, picks_smem
        )
    else:
        slots = _lane_slots(count, lane, EX1_LANES)
        units = 0
        rem_picks = gl.full([MAX_ROWS], -1, gl.int32, rl_rem)
    whole = slots * STEPS
    total = whole + units * HALF
    u0, w0 = _unit_start(whole, units, h)
    # The slot table usually lands well before xq: fill the ring meanwhile.
    gemv.lds_barrier()
    for a in gl.static_range(AHEAD):
        if a < total:
            _ex1_issue(
                w13, s13, experts, stride_we, stride_wn, stride_se, stride_sn,
                w_ring, s_ring, n0, a, whole, units, h, WORLD,
            )  # fmt: skip
    if not _xq_with_lane_table(R):
        # At 8 rows the slot table lands well before xq: the ring fills
        # while ex1 waits for the xq flags.
        # Reuse live picks for the flag mask. Poll the first needed row
        # in place of each unused row.
        if R > 1:
            need = _needed_rows_regs(picks, rem_picks, slots, units, R)
        else:
            need = _needed_rows(
                picks_smem, slots, units, R, REM_AT_W, _lane_max_slots(R, EX1_LANES)
            )
        first = gl.where(need == 0, 0, _lowest_bit(need))
        row = gl.minimum(f // 2, R - 1)
        row = gl.where(((need >> row) & 1) != 0, row, first)
        mb.poll_flags("xqf", mb.row_offset(row) + f % 2)
        mb.stamp(STAGE, trace.READY)
    x_smem, xs_smem = mxgemv.row_buffers(EX1_BK, STEPS)
    _load_xq(mb, x_smem, xs_smem)
    rl: gl.constexpr = gl.SliceLayout(1, mxgemv.acc_layout(nw, BLOCK_N))
    # Each K half sums in its own accumulator, and a slot's result is half
    # 0's plus half 1's: the order and rounding of the remainder units'
    # cross-task sum (and of the two-task K split this replaced), so every
    # slot's result is the same bits whichever way it ran.
    acc = mxgemv.zeros(w_ring)
    acc0 = mxgemv.zeros(w_ring)
    # Prefetch the loop's code again here, not only at the stage's entry:
    # the polls, the slot tables and the ring fill before the loop can be
    # long enough that the entry's window (icache.SPAN) ends inside the
    # loop, which then misses line by line (TP8, f r16: up to 7.8 KB of the
    # loop outside every window; -1.6 us a launch when prefetched).
    if PREFETCH:
        icache.ahead()
    for g in range(total):
        mxgemv.wait_step(gl.minimum(total - 1 - g, AHEAD - 1), AHEAD)
        if g + AHEAD < total:
            _ex1_issue(
                w13, s13, experts, stride_we, stride_wn, stride_se, stride_sn,
                w_ring, s_ring, n0, g + AHEAD, whole, units, h, WORLD,
            )  # fmt: skip
        in_remainder = (g >= u0) & (g < u0 + units * HALF)
        if in_remainder:
            t = g - u0
            xt = h * HALF + t
        else:
            t = (g - w0) % STEPS
            xt = t
        acc = mxgemv.mma_step(acc, x_smem, xs_smem, w_ring, s_ring, xt, g % EX1_BUFFERS)
        if in_remainder:
            if t == HALF - 1:
                _remainder_end(mb, acc, picks_smem, h, blk, rl, ROWS_IN_THREAD)
                acc = mxgemv.zeros(w_ring)
        else:
            if t == HALF - 1:
                acc0 = acc
                acc = mxgemv.zeros(w_ring)
            if t == STEPS - 1:
                k, pr, pk = _picked_rows(
                    mb, picks_smem, (g - w0) // STEPS, rl, ROWS_IN_THREAD
                )
                _put_h1(mb, acc0 + acc, k, pr, blk)
                acc = mxgemv.zeros(w_ring)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _ex2_issue(
    w2,
    s2,
    experts,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    w_ring,
    s_ring,
    n0,
    a,
    BUFFERS: gl.constexpr,
    WORLD: gl.constexpr,
):
    """Issue the lane's step ``a``, half ``a % EX2_STEPS`` of its slot ``a //
    EX2_STEPS``'s columns over all of K, into ring buffer ``a % BUFFERS``."""
    INTER: gl.constexpr = dims.inter(WORLD)
    w_desc, s_desc = _expert_descriptors(
        w2,
        s2,
        _expert_of(experts, a // EX2_STEPS),
        POOLED,
        INTER,
        stride_we,
        stride_wn,
        stride_se,
        stride_sn,
        EX2_BN,
        INTER,
    )
    mxgemv.issue_step(
        w_desc, s_desc, w_ring, s_ring, n0 + a % EX2_STEPS * EX2_BN, 0, a % BUFFERS
    )


@gluon.jit
def _combine(mb, own, picks_smem, j, blk, ROWS_IN_THREAD: gl.constexpr):
    """Half 1's end of the lane's slot ``j``: half 0's sums (``p1``) plus
    its own ``own``, SwiGLU, into ``h1`` (:func:`_put_h1`)."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    NB1: gl.constexpr = nb1(WORLD)
    rl: gl.constexpr = gl.SliceLayout(1, own.type.layout)
    k, pr, pk = _picked_rows(mb, picks_smem, j, rl, ROWS_IN_THREAD)
    r, c = mxgemv.result_indices(own)
    at = mb.row_offset(pr[:, None]) + (pk[:, None] * NB1 + blk) * BLOCK_N
    part = mb.poll("p1", at + c[None, :]).to(gl.float32, bitcast=True)
    _put_h1(mb, part + own, k, pr, blk)


@gluon.jit
def _put_h1(mb, total, k, pr, blk):
    """SwiGLU of the summed interleaved gate / up columns ``total [16,
    128]`` (half 0's partial first), rounded to BF16 and quantized, into
    ``h1`` of the rows that picked the slot (``k``, ``pr``: from
    :func:`_picked_rows`)."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    INTER: gl.constexpr = dims.inter(WORLD)
    H1_PAIRS: gl.constexpr = h1_pairs(WORLD)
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
def _load_h1(mb, picks_smem, j, ROWS_IN_THREAD: gl.constexpr):
    """Preload the lane's slot j. Keep row bases and picks with the pairs
    so a retry uses the same rows without repeating the LDS reductions."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    H1_PAIRS: gl.constexpr = h1_pairs(WORLD)
    nw: gl.constexpr = gl.num_warps()
    R: gl.constexpr = schedule.rows(mb.plan)
    if (R > 1) & (R <= 8):
        # A wave reads one row of words and its scales. Both share the
        # same pick. Redirect a missing pick to the first live row.
        wl: gl.constexpr = gl.BlockedLayout([1, 2], [1, 32], [nw, 1], [1, 0])
        sl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
        rl: gl.constexpr = gl.SliceLayout(1, wl)
        r = gl.arange(0, 8, rl)
        picks = picks_smem.index(j).slice(0, 8)
        # Slots past the count may still carry stale picks.
        raw = picks.load(rl)
        k = gl.where((r < R) & (raw >= 0) & (raw < TOP_K), raw, -1)
        every: gl.constexpr = gl.BlockedLayout([8], [32], [nw], [0])
        ra = gl.arange(0, 8, every)
        ka = picks.load(every)
        valid = (ra < R) & (ka >= 0) & (ka < TOP_K)
        first = gl.min(
            gl.where(valid, ra * TOP_K + gl.where(valid, ka, 0), 8 * TOP_K), axis=0
        )
        # Empty lanes preload but never poll. Keep the dummy address in row 0.
        first = first % (8 * TOP_K)
        pr = gl.where(k >= 0, r, first // TOP_K)
        pk = gl.where(k >= 0, k, first % TOP_K)
        atw = mb.row_offset(pr[:, None]) + pk[:, None] * H1_PAIRS
        ats = gl.convert_layout(atw, sl)
        ks = gl.convert_layout(k[:, None], sl)
    else:
        wl: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [nw, 1], [1, 0])
        sl: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [nw, 1], [1, 0])
        k, pr, pk = _picked_rows(
            mb, picks_smem, j, gl.SliceLayout(1, wl), ROWS_IN_THREAD
        )
        if ROWS_IN_THREAD:
            # The scale pairs' rows, built again in their own layout: cheaper
            # than converting the word pairs' rows across the waves.
            k_s, pr_s, pk_s = _picked_rows(
                mb, picks_smem, j, gl.SliceLayout(1, sl), ROWS_IN_THREAD
            )
            ks = k_s[:, None]
            ats = mb.row_offset(pr_s[:, None]) + pk_s[:, None] * H1_PAIRS
        else:
            ks = _rows_of(k, sl)
            ats = mb.row_offset(_rows_of(pr, sl)) + _rows_of(pk, sl) * H1_PAIRS
        atw = mb.row_offset(pr[:, None]) + pk[:, None] * H1_PAIRS
    at2 = _h1_at(atw, ats, WORLD)
    return mb.load_pairs(("h1", "h1"), at2), atw, ats, k, ks


@gluon.jit
def _h1_at(atw, ats, WORLD: gl.constexpr):
    """Offsets of all packed words and scale pairs within their rows."""
    INTER: gl.constexpr = dims.inter(WORLD)
    NB1: gl.constexpr = nb1(WORLD)
    c = gl.arange(0, INTER // 8, gl.SliceLayout(0, atw.type.layout))[None, :]
    cs = gl.arange(0, NB1, gl.SliceLayout(0, ats.type.layout))[None, :]
    return atw + c, ats + INTER // 8 + cs


@gluon.jit
def _gather_h1(mb, loaded, x_smem, xs_smem):
    """Poll the preloaded pairs, zeroing rows that did not pick this slot."""
    pairs, atw, ats, k, ks = loaded
    at2 = _h1_at(atw, ats, schedule.world(mb.plan))
    w, s = mb.poll_preloaded(("h1", "h1"), at2, pairs)
    words = _bytes(gl.where(k[:, None] >= 0, w, 0))
    scales = _scale_bytes(gl.where(ks >= 0, s, 0))
    if words.shape[0] == 8:
        # Restore the WMMA padding in each buffer before the CTA barrier.
        x_smem.index(0).slice(0, 8).store(words)
        x_smem.index(0).slice(8, 8).store(gl.zeros_like(words))
        xs_smem.index(0).slice(0, 8).store(scales)
        xs_smem.index(0).slice(8, 8).store(gl.zeros_like(scales))
    else:
        x_smem.index(0).store(words)
        xs_smem.index(0).store(scales)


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
    ROWS_IN_THREAD: gl.constexpr,
    STAGE: gl.constexpr,
):
    """ex2 task ``task``: lane ``15 - task // 16`` (of 16), output columns
    ``256 (task % 16) ..``, over the lane's slots in one weight stream.
    Lanes run in reverse CTA order: a CTA runs its ex1 task first, and ex1
    lane ``l`` (CTAs ``32 l ..``, :func:`ex1_stage`) has the most slots at
    ``l = 0`` as ex2 lane ``m`` has at ``m = 0``, so the CTAs that run ex1's
    most slots run ex2's fewest (ex1 lane ``l`` hosts ex2 lanes ``15 - 2 l``
    and ``14 - 2 l``). The first
    slot's weights issue once the slot table names it: a lane past 8 has
    no slot known from the route alone, and ex2 waits for ex1's
    intermediates well after the table anyway.

    Args:
        w2, s2: The regular path's gfx1250 w2 bytes and scales (strides as
            in :func:`ex1_stage`).
        ROWS_IN_THREAD: as :func:`_picked_rows`.
    """
    WORLD: gl.constexpr = schedule.world(mb.plan)
    INTER: gl.constexpr = dims.inter(WORLD)
    mb.stamp(STAGE, trace.START)
    nw: gl.constexpr = gl.num_warps()
    STEPS: gl.constexpr = EX2_STEPS
    BUFFERS: gl.constexpr = EX2_BUFFERS
    AHEAD: gl.constexpr = BUFFERS - 1
    lane = EX2_LANES - 1 - task // NB2
    blk = task % NB2
    n0 = blk * EX2_N
    picks_smem = _picks_buffer()
    # ex1's buffers may share this LDS: every wave is done with ex1's (its
    # last slot's row picks) before any overwrites them. No slot-table poll:
    # this CTA's ex1 task polled sltf already (ex1 and ex2 share their CTAs,
    # :func:`stages`), and the table's words load past the caches.
    gemv.lds_barrier()
    experts, count = _lane_table(mb, lane, picks_smem, EX2_LANES)
    total = _lane_slots(count, lane, EX2_LANES) * STEPS
    w_ring, s_ring = mxgemv.rings(EX2_BN, INTER, BUFFERS)
    # Every wave has stored its picks and read ex1's last buffers.
    gemv.lds_barrier()
    for a in gl.static_range(AHEAD):
        if a < total:
            _ex2_issue(
                w2, s2, experts, stride_we, stride_wn, stride_se, stride_sn,
                w_ring, s_ring, n0, a, BUFFERS, WORLD,
            )  # fmt: skip
    # A slot's rows over all of K, shared by its two steps.
    x_smem, xs_smem = mxgemv.row_buffers(INTER, 1)
    ol: gl.constexpr = gl.BlockedLayout([1, 1, 2], [1, 32, 1], [nw, 1, 1], [2, 1, 0])
    # The next slot's h1 pairs, loaded during this slot's last step (an
    # h1 poll at a slot's start was ~1.7-2.5 us of a ~3 us slot, U = 48).
    loaded = _load_h1(mb, picks_smem, 0, ROWS_IN_THREAD)
    for g in range(total):
        t = g % STEPS
        mxgemv.wait_step(gl.minimum(total - 1 - g, AHEAD - 1), AHEAD)
        if g + AHEAD < total:
            _ex2_issue(
                w2, s2, experts, stride_we, stride_wn, stride_se, stride_sn,
                w_ring, s_ring, n0, g + AHEAD, BUFFERS, WORLD,
            )  # fmt: skip
        if t == 0:
            # After the issue, so the ring stays full while the gather polls;
            # wait_step's barrier: every wave is done with the previous
            # slot's A buffers.
            _gather_h1(mb, loaded, x_smem, xs_smem)
            gemv.lds_barrier()
            if g == 0:
                mb.stamp(STAGE, trace.READY)
        if (t == STEPS - 1) & (g + 1 < total):
            loaded = _load_h1(mb, picks_smem, g // STEPS + 1, ROWS_IN_THREAD)
        # Each column's sum runs over all of K in one step, in the K order of
        # the two K steps it replaced: the same bits.
        acc = mxgemv.mma_step(
            mxgemv.zeros(w_ring), x_smem, xs_smem, w_ring, s_ring, 0, g % BUFFERS
        )
        v = gl.convert_layout(gl.reshape(acc.to(gl.bfloat16), [16, EX2_BN // 2, 2]), ol)
        lo, hi = gl.split(v)
        word = (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
            hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
        )
        wl: gl.constexpr = word.type.layout
        k, _, _ = _picked_rows(
            mb, picks_smem, g // STEPS, gl.SliceLayout(1, wl), ROWS_IN_THREAD
        )
        kw = k[:, None]
        rw = gl.arange(0, 16, gl.SliceLayout(1, wl))[:, None]
        cw = gl.arange(0, EX2_BN // 2, gl.SliceLayout(0, wl))[None, :]
        at = (RANK * TOP_K + kw) * (POOLED // 2) + (n0 + t * EX2_BN) // 2
        for p in gl.static_range(WORLD):
            mb.put_peer(
                "rr",
                dims.rr_striped_peer(p, RANK, WORLD),
                mb.row_offset(rw) + at + cw,
                word,
                mask=(kw >= 0) & (cw >= 0),
            )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def experts_stages(
    mb, pre_exp_gain, expert_ops, RANK: gl.constexpr, ROWS_IN_THREAD: gl.constexpr
):
    """A layer launch's xq, ex1 and ex2 tasks of this CTA (``expert_ops``:
    the w13, w13 scales, w2 and w2 scales, then their 8 strides, as
    ``layer.gluon_muse_spark_layer_gfx1250`` takes them). ``ROWS_IN_THREAD``:
    as :func:`_picked_rows` (the layer passes it for sliding layers)."""
    PLAN: gl.constexpr = mb.plan
    (
        w13,
        s13,
        w2,
        s2,
        s13_we,
        s13_wn,
        s13_se,
        s13_sn,
        s2_we,
        s2_wn,
        s2_se,
        s2_sn,
    ) = expert_ops
    task, active = schedule.stage_task(PLAN, "xq")
    if active:
        icache.ahead()
        xq_stage(mb, task, pre_exp_gain, "xq")
    task, active = schedule.stage_task(PLAN, "ex1")
    if active:
        icache.ahead()
        ex1_stage(
            mb,
            task,
            w13,
            s13,
            s13_we,
            s13_wn,
            s13_se,
            s13_sn,
            True,
            ROWS_IN_THREAD,
            "ex1",
        )
    task, active = schedule.stage_task(PLAN, "ex2")
    if active:
        icache.ahead()
        ex2_stage(
            mb, task, w2, s2, s2_we, s2_wn, s2_se, s2_sn, RANK, ROWS_IN_THREAD, "ex2"
        )
