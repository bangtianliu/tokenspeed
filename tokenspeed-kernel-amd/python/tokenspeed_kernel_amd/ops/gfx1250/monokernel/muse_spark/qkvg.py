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
# int32 words a row of the projection buffer: FP32 [K eighth][q | k | v row].
PROJ_WORDS = gl.constexpr(int(NEXT_KSPLIT) * int(GATE_ROW))

# FP32 partial sums [K quarter][row]: of q | k | v, and of the gate.
REGIONS = (
    ("qkvg", int(KSPLIT) * int(GATE_ROW)),
    ("gate", int(KSPLIT) * (int(QKVG) - int(GATE_ROW))),
)


def stages(bases: dict[str, int], own: bool) -> tuple[Stage, ...]:
    """QKVG (when the launch projects its own q | k | v: ``own``) and gate,
    placed by ``bases``."""
    qkv, gate = placement(bases, ("qkvg", "gate"))
    return (
        (Stage("qkvg", int(KSPLIT * QKV_BLOCKS), qkv, writes=("qkvg",)),) if own else ()
    ) + (
        Stage("gate", int(KSPLIT * GATE_BLOCKS), gate, writes=("gate",)),
    )


def next_stages(bases: dict[str, int]) -> tuple[Stage, ...]:
    """The next layer's q | k | v tasks (qnext), placed by ``bases``."""
    (qnext,) = placement(bases, ("qnext",))
    return (Stage("qnext", int(NEXT_KSPLIT * QKV_BLOCKS), qnext, reads=("anx",)),)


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
def qnext_issue(mb, task, w, STAGE: gl.constexpr):
    """Issue qnext task ``task``'s weight loads, its whole slice (nothing
    waits). Returns the descriptor and the LDS tiles for
    :func:`qnext_finish`.

    Args:
        w: The next layer's fused weight, BF16 ``[4608, 8192]``.
    """
    mb.stamp(STAGE, trace.START)
    desc = gemv.weight_descriptor(w, QKVG, HIDDEN, HIDDEN, GEMV_ROWS, BK)
    ring = gemv.weight_ring(desc, NEXT_TILES)
    n0 = task // NEXT_KSPLIT * GEMV_ROWS
    k0 = task % NEXT_KSPLIT * (HIDDEN // NEXT_KSPLIT)
    gemv.prefetch(desc, ring, n0, k0, NEXT_TILES)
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
