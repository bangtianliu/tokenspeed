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
"""Output projection and attention tail of one Muse Spark rank.

The gfx950 module (``ops/gfx950/monokernel/muse_spark/attn_tail.py``) on
gfx1250, for a group of ``world`` ranks (4 or 8). Every rank keeps whole
FP32 residual rows and reduces all 8192 columns of the output projection
itself (an all-reduce by replication), so the post-attention norms and the
MoE input need no exchange between ranks. Rank ``r`` owns hidden columns
``owned r .. owned (r + 1) - 1`` of ``h'`` (``owned`` = 8192 / world) for
the MoE tail and the router (its slice of their weights).

* oproj, 64 blocks of 128 output columns, each in ``ksplit`` K parts (1,
  2 or 4; the layer picks): the rank's ``o_proj`` partial (BF16 ``[8192,
  q_width]`` row-major, TDM-streamed; ``q_width`` 2048 at TP4, 1024 at
  TP8) of the gated head-norm output ``z``, rounded to BF16 like the
  regular path's partial. A whole TP4 block is 512 KiB, which one CTA streams at its own bandwidth (~8 us, most of it after
  ``z`` lands, as its ring holds a quarter); a K quarter of 128 KiB fits
  the ring before ``z`` lands. Every part puts its FP32 partial sums into
  this rank's ``op``; then part ``k`` adds the parts in part order for the
  ``k``-th share of the block's columns and puts that share of every row
  into every rank's ``red`` slot of this rank (``world`` times the puts of
  a reduce-scatter, for two fabric round trips fewer).
* tail1, tail2, the same tasks (16 a row of 512 columns up to 8 rows, 8 of
  1024 past them, :func:`tail_tasks`: the router keeps its CTAs):

  - tail1 sums the ``world`` ranks' partials in rank order and rounds to BF16
    (``b``), and puts four partial sums of its columns into the rank's
    ``ss1``: of ``b^2``, ``(beta b)^2``, ``(alpha h)(beta b)`` and
    ``(alpha h)^2``.
  - tail2, once the row's tasks put theirs: ``inv = rsqrt(mean(b^2) +
    1e-8)``, the residual gate ``h' = beta b inv + alpha h`` (the owned
    columns in ``hp``), and the pre-FFN norm ``u = h' rsqrt(mean(h'^2) +
    1e-5) bf16(w + 1)``, whose sum of squares expands in the four sums
    (:func:`norm_scales`). ``u`` goes as BF16 pairs into the rank's
    ``xin`` (the whole MoE input).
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
    POST_EPS,
    PRE_EPS,
)

OPROJ_COLS = GEMV_ROWS  # 128 output columns a task
OPROJ_BLOCKS = gl.constexpr(HIDDEN // OPROJ_COLS)  # 64
MAX_KSPLIT = gl.constexpr(4)
BK = gl.constexpr(128)
BUFFERS = gl.constexpr(6)
SUMS = gl.constexpr(4)  # partial sums a tail task puts (see tail_stages)

PEERS = ("red",)
MAX_TAIL_TASKS = gl.constexpr(16)  # a row's tail tasks up to 8 rows


def tail_tasks(rows: int) -> int:
    """A row's tail tasks: 16 up to 8 rows, then 8, so the tail stays on
    half the grid (the router runs on the other half)."""
    return int(MAX_TAIL_TASKS) if rows <= 8 else int(MAX_TAIL_TASKS) // 2


def regions(world: int) -> tuple[tuple[str, int], ...]:
    owned = dims.owned_of(world)
    return (
        # FP32 o_proj partials of the K parts [part][column]
        ("op", int(MAX_KSPLIT) * int(HIDDEN)),
        ("red", world * int(HIDDEN) // 2),  # BF16 pairs [source rank][column]
        ("ss1", int(MAX_TAIL_TASKS) * int(SUMS)),  # FP32 partial sums [task][sum]
        ("hp", owned),  # FP32 owned slice of the residual after attention (h')
        ("xin", int(HIDDEN) // 2),  # BF16 pairs of the whole MoE input
    )


def stages(bases: dict[str, int], rows: int, ksplit: int) -> tuple[Stage, ...]:
    """Oproj (in ``ksplit`` K parts, 1, 2 or 4), tail1 and tail2 of ``rows``
    token rows, placed by ``bases``."""
    if ksplit not in (1, 2, 4):
        raise ValueError(f"oproj ksplit: 1, 2 or 4, got {ksplit}")
    oproj, tail = placement(bases, ("oproj", "tail"))
    tasks = tail_tasks(rows) * rows
    return (
        # A block's K-part tasks read each other's op.
        Stage(
            "oproj",
            int(OPROJ_BLOCKS) * ksplit,
            oproj,
            reads=("z",),
            writes=("op", "red"),
        ),
        Stage("tail1", tasks, tail, reads=("red",), writes=("ss1",)),
        Stage("tail2", tasks, tail, reads=("ss1",), writes=("hp", "xin")),
    )


@gluon.jit
def oproj_stage(mb, task, w, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Oproj task ``task``: output columns ``128 (task // ksplit) ..`` of
    every row over K part ``task % ksplit`` (``ksplit``: the stage's tasks
    over 64).

    Args:
        w: The rank's ``o_proj``, BF16 ``[8192, q_width(world)]``,
            row-major.
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    Q: gl.constexpr = dims.q_width(schedule.world(mb.plan))
    OPROJ_KSPLIT: gl.constexpr = schedule.stage_tasks(mb.plan, STAGE) // OPROJ_BLOCKS
    OPROJ_K: gl.constexpr = Q // OPROJ_KSPLIT
    mb.stamp(STAGE, trace.START)
    blk = task // OPROJ_KSPLIT
    kq = task % OPROJ_KSPLIT
    n0 = blk * OPROJ_COLS
    k0 = kq * OPROJ_K
    desc = gemv.weight_descriptor(w, HIDDEN, Q, Q, OPROJ_COLS, BK)
    ring = gemv.weight_ring(desc, BUFFERS)
    # The weight streams while the task waits for z.
    gemv.prefetch(desc, ring, n0, k0, OPROJ_K // BK)
    xs = gemv.row_buffer(BK, OPROJ_K // BK)
    gemv.store_pair_rows(xs, mb, "z", k0)
    gemv.lds_barrier()
    mb.stamp(STAGE, trace.READY)
    out = gemv.gemv(xs, desc, ring, n0, k0)  # FP32 [16, 128]
    mb.stamp(STAGE, trace.COMPUTED)
    if OPROJ_KSPLIT == 1:
        _put_red(mb, out, blk, RANK)
    else:
        # The partial sums go out in whole lines (gemv.line_layout).
        out = gl.convert_layout(out, gemv.line_layout(gl.num_warps()))
        rr, cc = gemv.result_indices(out)
        rr = rr[:, None]
        mb.put(
            "op",
            mb.row_offset(gl.minimum(rr, R - 1)) + kq * HIDDEN + n0 + cc[None, :],
            out.to(gl.int32, bitcast=True),
            mask=(rr < R) & (cc[None, :] >= 0),
        )
        _reduce_part(mb, n0 + kq * (OPROJ_COLS // OPROJ_KSPLIT), OPROJ_KSPLIT, RANK)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _reduce_part(mb, n0, KSPLIT: gl.constexpr, RANK: gl.constexpr):
    """Columns ``n0 ..`` (a ``1 / KSPLIT`` share of a block) of every row:
    the K parts' FP32 partials from ``op`` added in part order, rounded to
    BF16 and put into every rank's ``red`` slot of this rank. Each part's
    task reduces its own share, so a task polls a quarter of the block (a
    single reducing task polled the whole block, ~2-4 us on one GPU)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    nw: gl.constexpr = gl.num_warps()
    PAIRS: gl.constexpr = OPROJ_COLS // KSPLIT // 2
    # The lane-pair assembly takes one column per lane. With two K
    # parts each lane has two columns, so keep in-thread packing.
    narrow: gl.constexpr = (KSPLIT == 4) & (R > 1) & (R <= 8)
    if narrow:
        # One row per wave. Adjacent lanes read the two elements of a pair.
        rows: gl.constexpr = 8
        lay: gl.constexpr = gl.BlockedLayout(
            [1, 1, 1], [1, 16, 2], [nw, 1, 1], [2, 1, 0]
        )
    else:
        rows: gl.constexpr = gemv.ROWS
        lay: gl.constexpr = gl.BlockedLayout(
            [1, 1, 2], [2, 16, 1], [nw, 1, 1], [2, 1, 0]
        )
    r = gl.arange(0, rows, gl.SliceLayout(1, gl.SliceLayout(2, lay)))
    p = gl.arange(0, PAIRS, gl.SliceLayout(0, gl.SliceLayout(2, lay)))
    e = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(1, lay)))
    at = (
        mb.row_offset(gl.minimum(r, R - 1))[:, None, None]
        + n0
        + 2 * p[None, :, None]
        + e[None, None, :]
    )
    if KSPLIT == 2:
        got = mb.poll_many(("op", "op"), (at, at + HIDDEN))
    else:
        got = mb.poll_many(
            ("op", "op", "op", "op"),
            (at, at + HIDDEN, at + 2 * HIDDEN, at + 3 * HIDDEN),
        )
    total = got[0].to(gl.float32, bitcast=True)
    if narrow:
        for q in gl.static_range(1, KSPLIT - 1):
            total += got[q].to(gl.float32, bitcast=True)
        # Keep the last FP32 add separate from the BF16 conversion so LLVM
        # cannot fold them into v_fma_mixlo_bf16.
        total = gl.inline_asm(
            "v_add_f32_e32 $0, $1, $2",
            "=v,v,v",
            [total, got[KSPLIT - 1].to(gl.float32, bitcast=True)],
            gl.float32,
            is_pure=True,
        )
        bf16_u32 = (
            total.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
        )
        # Intra-wave XOR-1 swizzle (offset 0x041f) with its DS wait in the same
        # asm block so LLVM cannot read $0 before the swizzle completes.
        hi_u32 = gl.inline_asm(
            "ds_swizzle_b32 $0, $1 offset:0x041f\ns_wait_dscnt 0x0",
            "=v,v",
            [bf16_u32],
            gl.int32,
            is_pure=False,
        )
        word = bf16_u32 | (hi_u32 << 16)
        r2 = r[:, None, None]
        p2 = p[None, :, None]
        e2 = e[None, None, :]
        col = p2 + e2 * 0
        mask = (r2 < R) & (e2 == 0)
    else:
        for q in gl.static_range(1, KSPLIT):
            total += got[q].to(gl.float32, bitcast=True)
        lo, hi = gl.split(total.to(gl.bfloat16))
        word = (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
            hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
        )
        wl: gl.constexpr = word.type.layout
        r2 = gl.arange(0, gemv.ROWS, gl.SliceLayout(1, wl))[:, None]
        p2 = gl.arange(0, PAIRS, gl.SliceLayout(0, wl))[None, :]
        col = p2
        mask = (r2 < R) & (p2 >= 0)
    for q in gl.static_range(schedule.world(mb.plan)):
        mb.put_peer(
            "red",
            dims.red_striped_peer(q, RANK, schedule.world(mb.plan)),
            mb.row_offset(gl.minimum(r2, R - 1)) + RANK * (HIDDEN // 2) + n0 // 2 + col,
            word,
            mask=mask,
        )


@gluon.jit
def _put_red(mb, out, blk, RANK: gl.constexpr):
    """Round the rank's o_proj block ``blk`` (FP32 ``[16, 128]``) to BF16
    and put it into every rank's ``red`` slot of this rank."""
    R: gl.constexpr = schedule.rows(mb.plan)
    task = blk
    nw: gl.constexpr = gl.num_warps()
    pairs: gl.constexpr = gl.BlockedLayout([1, 1, 2], [2, 16, 1], [nw, 1, 1], [2, 1, 0])
    values = gl.convert_layout(
        gl.reshape(out.to(gl.bfloat16), [gemv.ROWS, OPROJ_COLS // 2, 2]), pairs
    )
    lo, hi = gl.split(values)
    word = (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    wl: gl.constexpr = word.type.layout
    r = gl.arange(0, gemv.ROWS, gl.SliceLayout(1, wl))[:, None]
    p = gl.arange(0, OPROJ_COLS // 2, gl.SliceLayout(0, wl))[None, :]
    at = RANK * (HIDDEN // 2) + task * (OPROJ_COLS // 2) + p
    # One put serves every row; the padding rows past R are masked ((p >= 0)
    # is always true: it broadcasts the row mask to the words' shape).
    for q in gl.static_range(schedule.world(mb.plan)):
        mb.put_peer(
            "red",
            dims.red_striped_peer(q, RANK, schedule.world(mb.plan)),
            mb.row_offset(gl.minimum(r, R - 1)) + at,
            word,
            mask=(r < R) & (p >= 0),
        )


@gluon.constexpr_function
def sums_layout(num_warps):
    """Layout of ``[parts, SUMS]`` partial sums (``ss1``, ``ffn``)."""
    return gl.BlockedLayout([1, SUMS], [32, 1], [num_warps, 1], [1, 0])


@gluon.jit
def sums_index(PARTS: gl.constexpr, num_warps: gl.constexpr):
    """The pair index of each of ``PARTS`` parts' partial sums, in
    :func:`sums_layout`."""
    sl: gl.constexpr = sums_layout(num_warps)
    rt = gl.arange(0, PARTS, gl.SliceLayout(1, sl))[:, None]
    q = gl.arange(0, SUMS, gl.SliceLayout(0, sl))[None, :]
    return rt * SUMS + q


@gluon.constexpr_function
def row_tail_tasks(plan):
    """A row's tail tasks at ``plan``'s rows, as :func:`tail_tasks` counts
    them (a kernel cannot call that host function): the ``ss1`` parts that
    tail2 and topk sum."""
    rows = plan.plan.rows
    return int(MAX_TAIL_TASKS) if rows <= 8 else int(MAX_TAIL_TASKS) // 2


@gluon.jit
def norm_scales(got):
    """Post-projection and next-input norm scales from four partial sums:
    projection squares, gated squares, cross term, and residual squares."""
    total = gl.sum(got.to(gl.float32, bitcast=True), axis=0)  # [SUMS]
    q = gl.arange(0, SUMS, total.type.layout)
    ss_b = gl.sum(gl.where(q == 0, total, 0.0), axis=0)
    ss_bb = gl.sum(gl.where(q == 1, total, 0.0), axis=0)
    ss_x = gl.sum(gl.where(q == 2, total, 0.0), axis=0)
    ss_ah = gl.sum(gl.where(q == 3, total, 0.0), axis=0)
    inv = gl.rsqrt(ss_b / HIDDEN + POST_EPS)
    # The sum of h'^2 over all columns: inv^2 ss_bb + 2 inv ss_x + ss_ah.
    ss_h = gl.maximum(inv * inv * ss_bb + 2.0 * inv * ss_x + ss_ah, 0.0)
    return inv, gl.rsqrt(ss_h / HIDDEN + PRE_EPS)


@gluon.jit
def tail_stages(mb, task, h, alpha, beta, pre_gain, RANK: gl.constexpr):
    """Tail tasks ``task`` of tail1 and tail2: block ``task % T`` of the
    8192 columns of row ``task // T``, for ``T`` tasks a row
    (:func:`tail_tasks`).

    Args:
        h: The FP32 residual rows ``[rows, 8192]`` (the previous launch's).
        alpha, beta: FP32 residual-gate coefficients, all 8192 columns.
        pre_gain: FP32 ``bf16(w + 1)`` of the pre-FFN norm, all 8192
            columns.
    """
    mb.stamp("tail1", trace.START)
    WORLD: gl.constexpr = schedule.world(mb.plan)
    OWNED: gl.constexpr = dims.owned(WORLD)
    TT: gl.constexpr = row_tail_tasks(mb.plan)
    TC: gl.constexpr = HIDDEN // TT
    # A tail task's columns lie in one rank's owned slice (hp below).
    gl.static_assert(OWNED % TC == 0)
    row, task, _ = schedule.row_task(mb.plan, task, TT)
    mb = mb.row(row)
    h = h + row * HIDDEN
    nw: gl.constexpr = gl.num_warps()
    rl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, nw], [1, 0])
    src = gl.arange(0, WORLD, gl.SliceLayout(1, rl))
    j = gl.arange(0, TC // 2, gl.SliceLayout(0, rl))
    # The parameters load before the first poll: a load after a poll would
    # start only when the poll returns.
    c = task * TC + 2 * j
    beta_lo = gl.load(beta + c)
    beta_hi = gl.load(beta + c + 1)
    ah_lo = gl.load(alpha + c) * gl.load(h + c)
    ah_hi = gl.load(alpha + c + 1) * gl.load(h + c + 1)
    gain_lo = gl.load(pre_gain + c)
    gain_hi = gl.load(pre_gain + c + 1)
    (got,) = mb.poll_many(
        ("red",), (src[:, None] * (HIDDEN // 2) + task * (TC // 2) + j[None, :],)
    )
    mb.stamp("tail1", trace.READY)
    lo_all = (got << 16).to(gl.float32, bitcast=True)
    hi_all = (got & -65536).to(gl.float32, bitcast=True)
    # The rank order of the regular path's reduction: 0, then 1, ...
    lo = gl.zeros([TC // 2], gl.float32, gl.SliceLayout(0, rl))
    hi = gl.zeros([TC // 2], gl.float32, gl.SliceLayout(0, rl))
    for p in gl.static_range(WORLD):
        lo += gl.sum(gl.where(src[:, None] == p, lo_all, 0.0), axis=0)
        hi += gl.sum(gl.where(src[:, None] == p, hi_all, 0.0), axis=0)
    lo = lo.to(gl.bfloat16).to(gl.float32)
    hi = hi.to(gl.bfloat16).to(gl.float32)
    bb_lo = beta_lo * lo
    bb_hi = beta_hi * hi
    lanes: gl.constexpr = gl.BlockedLayout([1], [32], [nw], [0])
    q = gl.arange(0, SUMS, lanes)
    # Pack the four independent [TC // 2] reductions into one [TC // 2, 2, 2]
    # gl.sum so all four share one cross-wave LDS exchange (same intra-wave DPP
    # order, same cross-wave XOR 4,2,1 tree). Explicit gl.fma(lo, lo, hi * hi)
    # locks each sum's FMA contraction to v6s's order (round hi product, fuse lo).
    s_all = gl.join(
        gl.join(gl.fma(lo, lo, hi * hi), gl.fma(bb_lo, bb_lo, bb_hi * bb_hi)),
        gl.join(
            gl.fma(ah_lo, bb_lo, ah_hi * bb_hi), gl.fma(ah_lo, ah_lo, ah_hi * ah_hi)
        ),
    )
    t01, t23 = gl.split(gl.sum(s_all, axis=0, keep_dims=True))
    t0, t1 = gl.split(t01)
    t2, t3 = gl.split(t23)
    sums = gl.where(
        q == 0,
        gl.convert_layout(t0, lanes),
        gl.where(
            q == 1,
            gl.convert_layout(t1, lanes),
            gl.where(
                q == 2,
                gl.convert_layout(t2, lanes),
                gl.convert_layout(t3, lanes),
            ),
        ),
    )
    word = sums.to(gl.int32, bitcast=True)
    mb.put("ss1", task * SUMS + q, word)
    mb.stamp("tail1", trace.END)

    mb.stamp("tail2", trace.START)
    (got,) = mb.poll_many(("ss1",), (sums_index(TT, nw),))
    mb.stamp("tail2", trace.READY)
    inv, inv2 = norm_scales(got)
    hp_lo = gl.fma(beta_lo, lo * inv, ah_lo)
    hp_hi = gl.fma(beta_hi, hi * inv, ah_hi)
    if task * TC // OWNED == RANK:
        # The MoE tail reads the owned h' on other CTAs: through the
        # mailbox, not memory.
        mb.put("hp", c - RANK * OWNED, hp_lo.to(gl.int32, bitcast=True))
        mb.put("hp", c - RANK * OWNED + 1, hp_hi.to(gl.int32, bitcast=True))
    u_lo = hp_lo * inv2 * gain_lo
    u_hi = hp_hi * inv2 * gain_hi
    word = (u_lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        u_hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    mb.put("xin", c // 2, word)
    mb.stamp("tail2", trace.END)
