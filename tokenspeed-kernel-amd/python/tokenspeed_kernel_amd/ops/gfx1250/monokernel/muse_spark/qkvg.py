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
"""QKVG: the fused q | k | v | output-gate projection of one TP4 rank.

The rank's BF16 weight is ``[4608, 8192]``, read row-major in place
(``gemv``): a task takes ``GEMV_ROWS`` (128) weight rows and one K quarter
(2048 values, 512 KiB), so the q | k | v rows (0 .. 2559) and the gate rows
(2560 .. 4607) spread over 80 and 64 tasks.

* qkvg, 80 tasks: the q | k | v blocks. Attention waits for these only.
* gate, 64 tasks: the output-gate blocks. With ``bases`` of the default
  layout they sit on CTAs that run no qkvg task, so both stream at once.

A task issues its first weight tiles, reads its K quarter of the attention
input rows that the previous launch wrote, and publishes its 128 FP32
partial sums per row in the region's K-quarter slot. A consumer adds the
four quarters in order and rounds the sum to BF16, as the regular path
rounds its FP32 sums.

* qnext, 160 tasks (past one row): the next layer's q | k | v blocks, at
  the end of this launch, so that the next launch starts at its attention.
  A task takes one 128-row block and one K eighth (256 KiB): the whole
  slice fits in LDS, so its loads issue while the CTA's earlier tail tasks
  run, and only the GEMV waits for this launch's output rows (the tagged
  pairs ``anx``). It stores its FP32 partial sums to the next launch's
  projection buffer (``PROJ_WORDS`` words a row: [K eighth][q | k | v row]),
  whose consumers add the eight parts in order.
* gnext, 64 tasks (with qnext): the first half of each next-layer gate
  task (block ``task // 4``, the first 8 of the 16 weight tiles of K
  quarter ``task % 4``, 256 KiB, whole in LDS like a qnext slice). It
  stores its FP32 WMMA accumulator, unrounded, after the q | k | v words of
  the buffer row ([K quarter][gate row]). The next launch's gate task
  (:func:`gate_cont_stage`) loads it and runs the last 8 tiles on top: the
  WMMAs accumulate in the same order, so its quarter sums equal a whole
  gate task's bit for bit, and it streams 256 KiB instead of 512 KiB. On a
  full layer the gate tasks share CTAs with attention tasks, which waited
  for the whole 512 KiB stream (~5 us on the launch, single GPU).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import gemv, trace
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.dims import (
    GATE_ROW,
    GEMV_ROWS,
    HIDDEN,
    QKVG,
)

KSPLIT = gl.constexpr(4)
BK = gl.constexpr(128)  # K values a weight tile
TILES = gl.constexpr(HIDDEN // KSPLIT // BK)  # weight tiles a task
BUFFERS = gl.constexpr(4)  # LDS ring of weight tiles
QKV_BLOCKS = gl.constexpr(GATE_ROW // GEMV_ROWS)  # 20
GATE_BLOCKS = gl.constexpr((QKVG - GATE_ROW) // GEMV_ROWS)  # 16
NEXT_KSPLIT = gl.constexpr(8)
NEXT_TILES = gl.constexpr(HIDDEN // NEXT_KSPLIT // BK)  # weight tiles a qnext task
GATE_TASKS = gl.constexpr(KSPLIT * GATE_BLOCKS)  # 64
# int32 words a row of the projection buffer: FP32 [K eighth][q | k | v row],
# then the gnext accumulators [K quarter][gate row] (GATE_AT).
GATE_AT = gl.constexpr(int(NEXT_KSPLIT) * int(GATE_ROW))
PROJ_WORDS = gl.constexpr(int(GATE_AT) + int(KSPLIT) * (int(QKVG) - int(GATE_ROW)))
# A gnext task takes the first NEXT_TILES of a gate task's TILES (its slice
# is a qnext slice's size, so both share one LDS ring).
GATE_SPLIT_TILES = NEXT_TILES

# FP32 partial sums [K quarter][row]: of q | k | v, and of the gate.
REGIONS = (
    ("qkvg", int(KSPLIT) * int(GATE_ROW)),
    ("gate", int(KSPLIT) * (int(QKVG) - int(GATE_ROW))),
)


def stages(
    bases: dict[str, int], own: bool, cont: bool
) -> tuple[Stage, ...]:
    """QKVG (when the launch projects its own q | k | v: ``own``) and gate,
    placed by ``bases``; with ``cont``, only the gate tasks' second halves
    (gatec, :func:`gate_cont_stage`)."""
    qkv, gate = placement(bases, ("qkvg", "gate"))
    return (
        (Stage("qkvg", int(KSPLIT * QKV_BLOCKS), qkv, writes=("qkvg",)),) if own else ()
    ) + (
        Stage("gatec" if cont else "gate", int(GATE_TASKS), gate, writes=("gate",)),
    )


def next_stages(bases: dict[str, int], gnext: bool) -> tuple[Stage, ...]:
    """The next layer's q | k | v tasks (qnext) and, with ``gnext``, the
    first halves of its gate tasks (gnext), placed by ``bases``."""
    q_base, g_base = placement(bases, ("qnext", "gnext"))
    return (Stage("qnext", int(NEXT_KSPLIT * QKV_BLOCKS), q_base, reads=("anx",)),) + (
        (Stage("gnext", int(GATE_TASKS), g_base, reads=("anx",)),) if gnext else ()
    )


@gluon.jit
def _block_task(mb, task, w, a, a_stride, FIRST: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of a stage whose blocks start at weight block
    ``FIRST``: block ``FIRST + task // KSPLIT``, K quarter ``task % KSPLIT``.
    Returns the FP32 ``[16, GEMV_ROWS]`` sums, the block and the quarter."""
    R: gl.constexpr = schedule.rows(mb.plan)
    blk = task // KSPLIT
    quarter = task % KSPLIT
    n0 = (FIRST + blk) * GEMV_ROWS
    k0 = quarter * (HIDDEN // KSPLIT)
    desc = gemv.weight_descriptor(w, QKVG, HIDDEN, HIDDEN, GEMV_ROWS, BK)
    ring = gemv.weight_ring(desc, BUFFERS)
    gemv.prefetch(desc, ring, n0, k0, TILES)
    xs = gemv.row_buffer(BK, TILES)
    gemv.store_rows(xs, a, R, a_stride, k0, R <= gemv.SPREAD_ROWS)
    gemv.lds_barrier()
    mb.stamp(STAGE, trace.READY)
    out = gemv.gemv(xs, desc, ring, n0, k0)
    return out, blk, quarter


@gluon.jit
def _put_rows(mb, region: gl.constexpr, out, at):
    """Put every row's ``GEMV_ROWS`` partial sums of ``out`` at pair ``at``
    of the row's copy of ``region``. The put goes out from a blocked layout
    that holds each value in one lane: the WMMA result layout would store
    replicated values more than once."""
    R: gl.constexpr = schedule.rows(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    cl: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [nw, 1], [1, 0])
    # + 0.0 maps -0.0 to +0.0, as summing a row out of zeros does.
    v = gl.convert_layout(out + 0.0, cl)
    r = gl.arange(0, gemv.ROWS, gl.SliceLayout(1, cl))[:, None]
    i = gl.arange(0, out.shape[1], gl.SliceLayout(0, cl))[None, :]
    # (i >= 0) is always true: it broadcasts the row mask to the tile's shape.
    mb.put(
        region,
        mb.row_offset(gl.minimum(r, R - 1)) + at + i,
        v.to(gl.int32, bitcast=True),
        mask=(r < R) & (i >= 0),
    )


@gluon.jit
def qkvg_stage(mb, task, w, a, a_stride, STAGE: gl.constexpr):
    """QKVG task ``task``: K quarter ``task % 4`` of q | k | v rows
    ``128 (task // 4) ..`` of every token row.

    Args:
        w: The rank's fused weight, BF16 ``[4608, 8192]``, row-major.
        a: The attention input, BF16 ``[rows, 8192]`` with row stride
            ``a_stride`` (the previous launch's output).
    """
    mb.stamp(STAGE, trace.START)
    out, blk, quarter = _block_task(mb, task, w, a, a_stride, 0, STAGE)
    mb.stamp(STAGE, trace.COMPUTED)
    _put_rows(mb, "qkvg", out, quarter * GATE_ROW + blk * GEMV_ROWS)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def gate_stage(mb, task, w, a, a_stride, STAGE: gl.constexpr):
    """Gate task ``task``: K quarter ``task % 4`` of gate rows ``128 (task
    // 4) ..`` (rows ``2560 + 128 (task // 4) ..`` of ``w``)."""
    mb.stamp(STAGE, trace.START)
    out, blk, quarter = _block_task(mb, task, w, a, a_stride, QKV_BLOCKS, STAGE)
    mb.stamp(STAGE, trace.COMPUTED)
    _put_rows(mb, "gate", out, quarter * (QKVG - GATE_ROW) + blk * GEMV_ROWS)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def gate_cont_stage(mb, task, w, a, a_stride, proj, STAGE: gl.constexpr):
    """Gate task ``task`` of a launch whose previous launch ran gnext: the
    last ``TILES - GATE_SPLIT_TILES`` weight tiles of the task's K quarter,
    on top of the gnext accumulator in ``proj`` (int32 ``[rows,
    PROJ_WORDS]``, the launch's ``proj_in``). Puts what :func:`gate_stage`
    puts, bit for bit."""
    R: gl.constexpr = schedule.rows(mb.plan)
    mb.stamp(STAGE, trace.START)
    blk = task // KSPLIT
    quarter = task % KSPLIT
    n0 = (QKV_BLOCKS + blk) * GEMV_ROWS
    k0 = quarter * (HIDDEN // KSPLIT) + GATE_SPLIT_TILES * BK
    REST: gl.constexpr = TILES - GATE_SPLIT_TILES
    desc = gemv.weight_descriptor(w, QKVG, HIDDEN, HIDDEN, GEMV_ROWS, BK)
    ring = gemv.weight_ring(desc, BUFFERS)
    gemv.prefetch(desc, ring, n0, k0, REST)
    xs = gemv.row_buffer(BK, REST)
    gemv.store_rows(xs, a, R, a_stride, k0, R <= gemv.SPREAD_ROWS)
    layout: gl.constexpr = gemv.wmma_layout(gl.num_warps())
    r = gl.arange(0, gemv.ROWS, gl.SliceLayout(1, layout))[:, None]
    c = gl.arange(0, GEMV_ROWS, gl.SliceLayout(0, layout))[None, :]
    at = r * PROJ_WORDS + GATE_AT + quarter * (QKVG - GATE_ROW) + blk * GEMV_ROWS + c
    # Rows past the launch's are zero, as a whole task's padding rows.
    acc = gl.load(proj + at, mask=(r < R) & (c >= 0), other=0).to(
        gl.float32, bitcast=True
    )
    gemv.lds_barrier()
    mb.stamp(STAGE, trace.READY)
    out = gemv.gemv(xs, desc, ring, n0, k0, acc)
    mb.stamp(STAGE, trace.COMPUTED)
    _put_rows(mb, "gate", out, quarter * (QKVG - GATE_ROW) + blk * GEMV_ROWS)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def qnext_ring(w):
    """The descriptor of the next layer's fused weight (BF16 ``[4608,
    8192]``) and a qnext task's LDS tiles (its whole slice; nothing loads
    yet)."""
    desc = gemv.weight_descriptor(w, QKVG, HIDDEN, HIDDEN, GEMV_ROWS, BK)
    return desc, gemv.weight_ring(desc, NEXT_TILES)


@gluon.jit
def qnext_prefetch(mb, task, desc, ring, STAGE: gl.constexpr):
    """Issue qnext task ``task``'s weight loads, its whole slice (nothing
    waits)."""
    mb.stamp(STAGE, trace.START)
    n0 = task // NEXT_KSPLIT * GEMV_ROWS
    k0 = task % NEXT_KSPLIT * (HIDDEN // NEXT_KSPLIT)
    gemv.prefetch(desc, ring, n0, k0, NEXT_TILES)


@gluon.jit
def gnext_prefetch(mb, task, desc, ring, STAGE: gl.constexpr):
    """Issue gnext task ``task``'s weight loads (the first
    ``GATE_SPLIT_TILES`` tiles of gate task ``task``) into a
    :func:`qnext_ring` (nothing waits)."""
    mb.stamp(STAGE, trace.START)
    n0 = (QKV_BLOCKS + task // KSPLIT) * GEMV_ROWS
    k0 = task % KSPLIT * (HIDDEN // KSPLIT)
    gemv.prefetch(desc, ring, n0, k0, GATE_SPLIT_TILES)


@gluon.jit
def gnext_finish(mb, task, desc, ring, proj, STAGE: gl.constexpr):
    """Gnext task ``task`` after :func:`gnext_prefetch`: poll this launch's
    output rows of the task's K range (``anx``) and store the FP32 WMMA
    accumulator of its 128 gate rows to ``proj`` (int32 ``[rows,
    PROJ_WORDS]``, at ``GATE_AT``), for the next launch's
    :func:`gate_cont_stage`."""
    R: gl.constexpr = schedule.rows(mb.plan)
    blk = task // KSPLIT
    quarter = task % KSPLIT
    n0 = (QKV_BLOCKS + blk) * GEMV_ROWS
    k0 = quarter * (HIDDEN // KSPLIT)
    xs = gemv.row_buffer(BK, GATE_SPLIT_TILES)
    gemv.store_pair_rows(xs, mb, "anx", k0)
    gemv.lds_barrier()
    mb.stamp(STAGE, trace.READY)
    acc = gemv.gemv(xs, desc, ring, n0, k0)
    mb.stamp(STAGE, trace.COMPUTED)
    r, c = gemv.result_indices(acc)
    r = r[:, None]
    c = c[None, :]
    at = r * PROJ_WORDS + GATE_AT + quarter * (QKVG - GATE_ROW) + blk * GEMV_ROWS + c
    # Unrounded and with its sign of zero: the next launch continues it.
    gl.store(proj + at, acc.to(gl.int32, bitcast=True), mask=(r < R) & (c >= 0))
    mb.stamp(STAGE, trace.END)


@gluon.jit
def qnext_issue(mb, task, w, STAGE: gl.constexpr):
    """Issue qnext task ``task``'s weight loads, its whole slice (nothing
    waits). Returns the descriptor and the LDS tiles for
    :func:`qnext_finish`.

    Args:
        w: The next layer's fused weight, BF16 ``[4608, 8192]``.
    """
    desc, ring = qnext_ring(w)
    qnext_prefetch(mb, task, desc, ring, STAGE)
    return desc, ring


@gluon.jit
def qnext_finish(mb, task, desc, ring, proj, STAGE: gl.constexpr):
    """Qnext task ``task`` after :func:`qnext_issue`: poll this launch's
    output rows of the task's K eighth (``anx``), and store the FP32 partial
    sums of its 128 rows to ``proj`` (int32 ``[rows, PROJ_WORDS]``)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    eighth = task % NEXT_KSPLIT
    n0 = task // NEXT_KSPLIT * GEMV_ROWS
    k0 = eighth * (HIDDEN // NEXT_KSPLIT)
    xs = gemv.row_buffer(BK, NEXT_TILES)
    gemv.store_pair_rows(xs, mb, "anx", k0)
    gemv.lds_barrier()
    mb.stamp(STAGE, trace.READY)
    out = gemv.gemv(xs, desc, ring, n0, k0)
    mb.stamp(STAGE, trace.COMPUTED)
    nw: gl.constexpr = gl.num_warps()
    cl: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [nw, 1], [1, 0])
    # + 0.0 maps -0.0 to +0.0, as summing a row out of zeros does.
    v = gl.convert_layout(out + 0.0, cl)
    r = gl.arange(0, gemv.ROWS, gl.SliceLayout(1, cl))[:, None]
    i = gl.arange(0, out.shape[1], gl.SliceLayout(0, cl))[None, :]
    at = r * PROJ_WORDS + eighth * GATE_ROW + n0 + i
    # (i >= 0) is always true: it broadcasts the row mask to the tile's shape.
    gl.store(proj + at, v.to(gl.int32, bitcast=True), mask=(r < R) & (i >= 0))
    mb.stamp(STAGE, trace.END)
