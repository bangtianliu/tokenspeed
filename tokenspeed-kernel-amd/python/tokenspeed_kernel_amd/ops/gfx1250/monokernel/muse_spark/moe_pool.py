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
"""Pre-expert projection (the pooler) of one Muse Spark rank.

The rank computes 1024 of the 4096 pooled columns. At TP8 the BF16
weight contains its own 512 rows followed by its twin's 512 rows.
The gfx950 pooler (``ops/gfx950/monokernel/
muse_spark/moe_pool.py``) takes 16-row blocks over the whole K. The
gfx1250 GEMV covers 128 rows a task, so 8 blocks over the whole K would
stream 2 MiB each on 8 CTAs. K splits instead, and one hop on this GPU
combines the parts:

* pool, 64 tasks, each covering one 128-row block and one K eighth (1024 values, 256
  KiB) times the MoE input rows of that K range. A task polls those rows'
  tagged pairs in ``xin`` and puts FP32 partial sums into this rank's
  ``pp``.
* pred, eight tasks per row, one per block. It sums the eighths in order,
  rounds to BF16 like the regular path, and puts the 128 values into every
  intra-node peer's ``cg`` (4 peers on the local node at TP4 and 2-node TP8),
  so every rank gets the whole pooled rows (4096 each,
  rank-major) as BF16 pairs.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import gemv, trace
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import dims
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.dims import (
    GEMV_ROWS,
    HIDDEN,
    POOLED,
)

KSPLIT = gl.constexpr(8)
KCHUNK = gl.constexpr(HIDDEN // KSPLIT)  # 1024
BK = gl.constexpr(128)
BUFFERS = gl.constexpr(8)  # the whole K eighth (256 KiB): it streams before xin lands

PEERS = ("cg",)


@gluon.constexpr_function
def blocks_of(world: int) -> int:
    """128-row blocks of a rank's node-local pooled columns: 8 at TP4 and TP8
    (at TP8: 4 own blocks followed by 4 remote-twin blocks)."""
    return dims.pool_rows_local_of(world) // int(GEMV_ROWS)


@gluon.constexpr_function
def blocks(world):
    return blocks_of(world)


def regions(world: int) -> tuple[tuple[str, int], ...]:
    return (
        # FP32 partial sums [eighth][col]
        ("pp", int(KSPLIT) * dims.pool_rows_local_of(world)),
        ("cg", int(POOLED) // 2),  # BF16 pairs of the pooled row
    )


def stages(bases: dict[str, int], rows: int, world: int) -> tuple[Stage, ...]:
    """Pool and pred of ``rows`` rows, placed by ``bases``."""
    pool, pred = placement(bases, ("pool", "pred"))
    n = blocks_of(world)
    return (
        Stage(
            "pool",
            n * int(KSPLIT),
            pool,
            reads=("xin",),
            writes=("pp",),
        ),
        Stage("pred", n * rows, pred, reads=("pp",), writes=("cg",)),
    )


@gluon.jit
def pool_ring(w, WORLD: gl.constexpr):
    """The descriptor and LDS ring of the pool tasks' weights, for
    :func:`pool_prefetch` and :func:`pool_stage`.

    Args:
        w: This rank's node-local pooler rows, BF16
            ``[pool_rows_local_of(WORLD), 8192]``, row-major.
    """
    POOL_ROWS: gl.constexpr = dims.pool_rows_local_of(WORLD)
    desc = gemv.weight_descriptor(w, POOL_ROWS, HIDDEN, HIDDEN, GEMV_ROWS, BK)
    return desc, gemv.weight_ring(desc, BUFFERS)


@gluon.jit
def pool_prefetch(task, desc, ring):
    """Issue pool task ``task``'s weight loads, its whole K eighth (nothing
    waits). The CTA issues them before its attention tail tasks, while HBM
    is idle (the tail moves no weights): issued at the pool task's start,
    the 256 KiB were still landing when xin did."""
    gemv.prefetch(
        desc, ring, task // KSPLIT * GEMV_ROWS, task % KSPLIT * KCHUNK, KCHUNK // BK
    )


@gluon.jit
def pool_stage(mb, task, desc, ring, STAGE: gl.constexpr):
    """Pool task ``task`` after :func:`pool_prefetch`: pooled columns
    ``128 (task // 8) ..`` of this rank over K eighth ``task % 8``, for
    every row."""
    R: gl.constexpr = schedule.rows(mb.plan)
    POOL_ROWS: gl.constexpr = dims.pool_rows_local_of(schedule.world(mb.plan))
    mb.stamp(STAGE, trace.START)
    blk = task // KSPLIT
    eighth = task % KSPLIT
    n0 = blk * GEMV_ROWS
    k0 = eighth * KCHUNK
    xs = gemv.row_buffer(BK, KCHUNK // BK)
    gemv.store_pair_rows(xs, mb, "xin", k0)
    gemv.lds_barrier()
    mb.stamp(STAGE, trace.READY)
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
    """Pred task ``task``: block ``task % blocks`` of row ``task // blocks``:
    the sum of its eighths in order, rounded to BF16, into every intra-node
    rank's ``cg`` (at TP8, blocks 0..3 fill RANK's slot and 4..7 fill
    RANK ^ 4's slot)."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    POOL_ROWS: gl.constexpr = dims.pool_rows_local_of(WORLD)
    SHARD_ROWS: gl.constexpr = dims.pool_rows(WORLD)
    OWN_BLOCKS: gl.constexpr = SHARD_ROWS // GEMV_ROWS
    POOL_WORLD: gl.constexpr = dims.pool_world(WORLD)
    NODE_BASE: gl.constexpr = dims.node_base(RANK)
    TWIN: gl.constexpr = dims.remote_twin(RANK, WORLD)
    mb.stamp(STAGE, trace.START)
    row, blk, _ = schedule.row_task(mb.plan, task, blocks(WORLD))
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
    # The sum runs over the eighths, which the poll's layout spreads over the
    # waves: summed there, each of the KSPLIT masked sums below was a
    # cross-wave reduction through LDS behind barriers (~1.4 us at 8 and 16
    # rows). One exchange gives a thread all eighths of
    # its pairs, and the same sums run in its registers: each is one eighth
    # plus zeros, so the bits are those of the cross-wave sums.
    tl: gl.constexpr = gl.BlockedLayout(
        [KSPLIT, 1, 2], [1, 32, 1], [1, nw, 1], [2, 1, 0]
    )
    parts = gl.convert_layout(got.to(gl.float32, bitcast=True), tl)
    st = gl.arange(0, KSPLIT, gl.SliceLayout(1, gl.SliceLayout(2, tl)))[:, None, None]
    total = gl.sum(gl.where(st == 0, parts, 0.0), axis=0)
    for k in gl.static_range(1, KSPLIT):
        total += gl.sum(gl.where(st == k, parts, 0.0), axis=0)
    total = gl.convert_layout(total, gl.SliceLayout(0, pl))
    lo, hi = gl.split(total.to(gl.bfloat16))
    word = (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    # The puts go out as [rank, word], one rank's copy a wave group: in
    # ``word``'s layout every wave holds every word, so one wave issued all
    # WORLD copies, and the compiler placed each copy's store out of line
    # (a cold-code round trip a rank, ~3 us of that wave at TP8).
    WORDS: gl.constexpr = GEMV_ROWS // 2
    gl.static_assert(nw % POOL_WORLD == 0)
    ul: gl.constexpr = gl.BlockedLayout(
        [1, 1], [1, 32], [POOL_WORLD, nw // POOL_WORLD], [1, 0]
    )
    dst = NODE_BASE + gl.arange(0, POOL_WORLD, gl.SliceLayout(1, ul))[:, None]
    w = gl.arange(0, WORDS, gl.SliceLayout(0, ul))[None, :]
    lrank = gl.where(blk < OWN_BLOCKS, RANK, TWIN)
    lblk = gl.where(blk < OWN_BLOCKS, blk, blk - OWN_BLOCKS)
    at = lrank * (SHARD_ROWS // 2) + lblk * WORDS + w + gl.zeros_like(dst)
    pw = gl.convert_layout(word, gl.SliceLayout(0, ul))[None, :] + gl.zeros_like(dst)
    mb.put_peers("cg", dst, at, pw)
    mb.stamp(STAGE, trace.COMPUTED)
    mb.stamp(STAGE, trace.END)
