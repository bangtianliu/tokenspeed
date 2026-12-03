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
"""Pre-expert projection (the pooler) of one Muse Spark TP4 rank.

The rank computes 1024 of the 4096 pooled columns (BF16 weight ``[1024,
8192]``, row-major). The gfx950 pooler (``ops/gfx950/monokernel/
muse_spark/moe_pool.py``) takes 16-row blocks over the whole K. The
gfx1250 GEMV covers 128 rows a task, so 8 blocks over the whole K would
stream 2 MiB each on 8 CTAs. K splits instead, and one hop on this GPU
combines the parts:

* pool, 64 tasks: one 128-row block and one K eighth (1024 values, 256
  KiB) times the MoE input rows of that K range. A task polls only the
  attention tail's flags of its K range (8 tail tasks a row), loads their
  words past the caches, and puts FP32 partial sums into this rank's
  ``pp``.
* pred, 8 tasks a row: one block of a row. It sums the eighths in order,
  rounds to BF16 like the regular path, and puts the 128 values into every
  rank's ``cg``, so every rank gets the whole pooled rows (4096 each,
  rank-major) as BF16 pairs.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import gemv, mailbox, trace
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.attn_tail import (
    TAIL_COLS,
    TAIL_TASKS,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.dims import (
    GEMV_ROWS,
    HIDDEN,
    OWNED,
    POOLED,
    WORLD,
)

POOL_ROWS = gl.constexpr(POOLED // WORLD)  # pooled columns a rank computes
BLOCKS = gl.constexpr(POOL_ROWS // GEMV_ROWS)  # 8
KSPLIT = gl.constexpr(8)
KCHUNK = gl.constexpr(HIDDEN // KSPLIT)  # 1024
BK = gl.constexpr(128)
BUFFERS = gl.constexpr(4)

PEERS = ("cg",)


def regions() -> tuple[tuple[str, int], ...]:
    return (
        ("pp", int(KSPLIT) * int(POOL_ROWS)),  # FP32 partial sums [eighth][col]
        ("cg", int(POOLED) // 2),  # BF16 pairs of the pooled row
    )


def stages(bases: dict[str, int], rows: int) -> tuple[Stage, ...]:
    """Pool and pred of ``rows`` rows, placed by ``bases``."""
    pool, pred = placement(bases, ("pool", "pred"))
    return (
        Stage(
            "pool",
            int(BLOCKS * KSPLIT),
            pool,
            reads=("xin", "xflag"),
            writes=("pp",),
        ),
        Stage("pred", int(BLOCKS) * rows, pred, reads=("pp",), writes=("cg",)),
    )


@gluon.jit
def pool_stage(mb, task, w, STAGE: gl.constexpr):
    """Pool task ``task``: pooled columns ``128 (task // 8) ..`` of this
    rank over K eighth ``task % 8``, for every row.

    Args:
        w: This rank's pooler rows, BF16 ``[1024, 8192]``, row-major.
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    mb.stamp(STAGE, trace.START)
    blk = task // KSPLIT
    eighth = task % KSPLIT
    n0 = blk * GEMV_ROWS
    k0 = eighth * KCHUNK
    desc = gemv.weight_descriptor(w, POOL_ROWS, HIDDEN, HIDDEN, GEMV_ROWS, BK)
    ring = gemv.weight_ring(desc, BUFFERS)
    gemv.prefetch(desc, ring, n0, k0, KCHUNK // BK)
    # The tail tasks that publish this K range: rank k0 // 2048's tasks
    # (k0 % 2048) / 128 .. + 7, in every row.
    F: gl.constexpr = KCHUNK // TAIL_COLS
    lanes = gl.arange(0, 32 * gl.num_warps(), mailbox.lane_layout(gl.num_warps()))
    first = (k0 // OWNED) * TAIL_TASKS + (k0 % OWNED) // TAIL_COLS
    flag = mb.row_offset(gl.minimum(lanes // F, R - 1)) + first + lanes % F
    mb.poll_flags("xflag", flag)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    xs = gemv.row_buffer(BK, KCHUNK // BK)
    gemv.store_word_rows(xs, mb, "xin", k0)
    gl.barrier()
    out = gemv.gemv(xs, desc, ring, n0, k0)  # FP32 [16, 128]
    mb.stamp(STAGE, trace.COMPUTED)
    nw: gl.constexpr = gl.num_warps()
    cl: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [nw, 1], [1, 0])
    v = gl.convert_layout(out, cl)
    r = gl.arange(0, gemv.ROWS, gl.SliceLayout(1, cl))[:, None]
    i = gl.arange(0, GEMV_ROWS, gl.SliceLayout(0, cl))[None, :]
    mb.put(
        "pp",
        mb.row_offset(gl.minimum(r, R - 1)) + eighth * POOL_ROWS + n0 + i,
        v.to(gl.int32, bitcast=True),
        mask=(r < R) & (i >= 0),
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def pred_stage(mb, task, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Pred task ``task``: block ``task % 8`` of row ``task // 8``: the sum
    of its eighths in order, rounded to BF16, into every rank's ``cg``."""
    mb.stamp(STAGE, trace.START)
    row, blk, _ = schedule.row_task(mb.plan, task, BLOCKS)
    mb = mb.row(row)
    nw: gl.constexpr = gl.num_warps()
    # [eighth, column pair, 2]: a thread holds both values of its pairs.
    pl: gl.constexpr = gl.BlockedLayout([1, 1, 2], [1, 32, 1], [nw, 1, 1], [2, 1, 0])
    s = gl.arange(0, KSPLIT, gl.SliceLayout(1, gl.SliceLayout(2, pl)))
    p = gl.arange(0, GEMV_ROWS // 2, gl.SliceLayout(0, gl.SliceLayout(2, pl)))
    e = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(1, pl)))
    col = blk * GEMV_ROWS + 2 * p[None, :, None] + e[None, None, :]
    got = mb.poll("pp", s[:, None, None] * POOL_ROWS + col)
    mb.stamp(STAGE, trace.READY)
    parts = got.to(gl.float32, bitcast=True)
    total = gl.sum(gl.where(s[:, None, None] == 0, parts, 0.0), axis=0)
    for k in gl.static_range(1, KSPLIT):
        total += gl.sum(gl.where(s[:, None, None] == k, parts, 0.0), axis=0)
    lo, hi = gl.split(total.to(gl.bfloat16))
    word = (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    pw = gl.arange(0, GEMV_ROWS // 2, word.type.layout)
    at = RANK * (POOL_ROWS // 2) + blk * (GEMV_ROWS // 2) + pw
    for r in gl.static_range(WORLD):
        mb.put_peer("cg", r, at, word)
    mb.stamp(STAGE, trace.COMPUTED)
    mb.stamp(STAGE, trace.END)
