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
"""Combine, post-expert projection and layer boundary of one Muse Spark
rank.

The gfx950 module (``ops/gfx950/monokernel/muse_spark/moe_tail.py``) on
gfx1250, for a group of ``world`` ranks. Rank ``r`` owns pooled columns
``pool_rows r ..`` of the expert outputs and hidden columns ``owned r ..``
of the residual (1024 and 2048 at TP4, 512 and 1024 at TP8).

* comb1, comb2, the same tasks (32 a row of 128 pooled columns, 16 of 256
  past 8 rows, so a launch fits the grid): every rank combines all 4096
  columns, since ex2 puts every rank's partials to every rank. The
  rank-order sum of the ``world`` ranks' BF16 route partials (``rr``), rounded to
  BF16, times the post-expert gain; then each route's RMS norm over all
  4096 columns (the tasks' partial sums of squares meet in ``ss3``, on
  the rank) and the weighted sum of the 8 routes, rounded to BF16, into
  the rank's ``cmb``.
* unpool, ``16 blocks`` tasks (256 at TP4, 128 at TP8): the post-expert
  projection (BF16 ``[owned, 4096]`` a rank, 16 MiB at TP4) in ``blocks``
  (16 at TP4, 8 at TP8) blocks of 128 owned hidden columns times 16 K parts
  of 256, on the TDM GEMV block. A task polls the K range of every combined
  row and puts FP32 partial sums to this rank (``up``). The gfx950 stage
  takes the whole K on 64 tasks; here a block's 1 MiB would hold one CTA
  for its whole stream.
* unr, ``blocks`` tasks a row: one 128-column block of a row. It sums the block's
  16 partials, rounds to BF16 (``p``), and as gfx950's unpool epilogue puts
  ``p`` (two BF16 values a word), ``alpha h'`` and four partial sums, of
  ``y^2``, ``(beta y)^2``, ``(alpha h')(beta y)`` and ``(alpha h')^2``
  (``y = p`` times the post-FFN gain), into every rank's ``ffn``.
* out, 16 tasks a row of 512 hidden columns: from every rank's ``ffn``, the
  inverse RMS of the post-FFN norm and of the next layer's input norm
  (:func:`.attn_tail.norm_scales`, which the four sums feed in the same
  order), the residual gate ``h'' = beta y inv + alpha h'`` and the next
  layer's input norm. The result goes to the next attention input (BF16,
  whole rows) and the tasks of the rank's owned columns store ``h''``
  (FP32).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import gemv, icache, mailbox, trace
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import dims
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.attn_tail import (
    norm_scales,
    sums_layout,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.dims import (
    GEMV_ROWS,
    HIDDEN,
    POOLED,
    POST_EPS,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.moe_experts import (
    TOP_K,
)

MAX_COMB_TASKS = gl.constexpr(32)  # a row's comb tasks up to 8 rows
UKS = gl.constexpr(16)  # unpool K parts
UK = gl.constexpr(POOLED // UKS)  # 256
UBK = gl.constexpr(128)
UBUFFERS = gl.constexpr(3)
SUMS = gl.constexpr(4)
OUT_TASKS = gl.constexpr(16)
AH_AT = gl.constexpr(int(HIDDEN) // 2)  # where ``alpha h'`` starts in ``ffn``
SUMS_AT = gl.constexpr(3 * int(HIDDEN) // 2)  # where the sums start in ``ffn``

PEERS = ("ffn",)


@gluon.constexpr_function
def blocks_of(world: int) -> int:
    """128-column blocks of a rank's owned hidden columns: 16 at TP4, 8 at
    TP8."""
    return dims.owned_of(world) // int(GEMV_ROWS)


@gluon.constexpr_function
def unpool_tasks_of(world: int) -> int:
    return blocks_of(world) * int(UKS)


@gluon.constexpr_function
def blocks(world):
    return blocks_of(world)


@gluon.constexpr_function
def unpool_tasks(world):
    return unpool_tasks_of(world)


def comb_tasks(rows: int) -> int:
    """A row's comb tasks: 32 up to 8 rows, then 16, so a launch's comb
    tasks fit the 256-CTA grid."""
    return int(MAX_COMB_TASKS) if rows <= 8 else int(MAX_COMB_TASKS) // 2


def regions(world: int) -> tuple[tuple[str, int], ...]:
    k = int(TOP_K)
    return (
        ("ss3", int(MAX_COMB_TASKS) * k),  # FP32 [task][route]
        ("cmb", int(POOLED) // 2),  # BF16 pairs of the combined row
        ("up", int(UKS) * dims.owned_of(world)),  # FP32 [K part][owned column]
        # BF16 pairs of p, FP32 alpha h' [column], then the FP32 sums:
        # [rank][block][sum].
        ("ffn", int(SUMS_AT) + world * blocks_of(world) * int(SUMS)),
        # BF16 pairs of the next attention input, for the launch's qnext.
        ("anx", int(HIDDEN) // 2),
    )


def stages(
    bases: dict[str, int], rows: int, publish: bool, world: int
) -> tuple[Stage, ...]:
    """comb1, comb2, unpool, unr and out of ``rows`` token rows, placed by
    ``bases``. With ``publish`` out also puts the next attention input
    rows in ``anx``, for the launch's qnext."""
    comb, unpool, unr, out = placement(bases, ("comb", "unpool", "unr", "out"))
    c = comb_tasks(rows) * rows
    return (
        Stage("comb1", c, comb, reads=("rr", "route"), writes=("ss3",)),
        Stage("comb2", c, comb, reads=("ss3", "route"), writes=("cmb",)),
        Stage("unpool", unpool_tasks_of(world), unpool, reads=("cmb",), writes=("up",)),
        Stage("unr", blocks_of(world) * rows, unr, reads=("up", "hp"), writes=("ffn",)),
        Stage(
            "out",
            int(OUT_TASKS) * rows,
            out,
            reads=("ffn",),
            writes=("anx",) if publish else (),
        ),
    )


@gluon.jit
def _bf16_word(lo, hi):
    """FP32 ``lo`` and ``hi`` rounded to BF16, as one int32 pair word
    (``lo`` in the low half), in ``lo``'s layout."""
    return (lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
    )


@gluon.jit
def _bf16_half_of_stored(x):
    """FP32 ``x`` rounded to BF16 (nearest, ties to even) by integer
    arithmetic on its bits, in the low 16 bits of an int32: a NaN keeps its
    sign and payload's top bits, quieted, as a BF16 conversion gives it."""
    b = x.to(gl.int32, bitcast=True)
    # Arithmetic shifts: the final mask keeps only the low 16 bits.
    top = b >> 16
    nan = (b & 0x7FFFFFFF) > 0x7F800000
    return gl.where(nan, top | 0x40, (b + 0x7FFF + (top & 1)) >> 16) & 0xFFFF


@gluon.jit
def _bf16_word_of_stored(lo, hi):
    """:func:`_bf16_word` of FP32 values as stored: unlike a conversion,
    the integer rounding cannot fuse with the arithmetic that computes
    ``lo`` and ``hi`` (a fused FMA and conversion rounds the exact result
    once, which differs at BF16 halfway points)."""
    return _bf16_half_of_stored(lo) | (_bf16_half_of_stored(hi) << 16)


@gluon.jit
def _lo(word):
    return (word << 16).to(gl.float32, bitcast=True)


@gluon.jit
def _hi(word):
    return (word & -65536).to(gl.float32, bitcast=True)


@gluon.jit
def comb_stages(
    mb, task, pen_gain, up_desc, up_ring, up_task, up_active, RANK: gl.constexpr
):
    """Comb1 and comb2 task ``task``: block ``task % T`` of the pooled
    columns of row ``task // T``, for ``T`` tasks a row (:func:`comb_tasks`).

    Args:
        pen_gain: FP32 ``bf16(w + 1)`` of the post-expert norm, all 4096
            columns.
        up_desc, up_ring: :func:`unpool_ring` of the CTA's unpool task.
        up_task, up_active: the CTA's unpool task, and whether it has one:
            its first weight tiles issue once comb1's inputs have arrived
            (:func:`unpool_stage` then issues none).
    """
    WORLD: gl.constexpr = schedule.world(mb.plan)
    mb.stamp("comb1", trace.START)
    COMB_TASKS: gl.constexpr = schedule.stage_tasks(mb.plan, "comb1") // schedule.rows(
        mb.plan
    )
    COMB_COLS: gl.constexpr = POOLED // COMB_TASKS
    row, task, _ = schedule.row_task(mb.plan, task, COMB_TASKS)
    mb = mb.row(row)
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(nw == 8, "comb lays out a route a wave")
    # [source, route, pair]: the 4 source ranks in a thread's registers, so
    # the rank-order sum stays in a thread; a route a wave; the pairs over
    # the lanes.
    L3: gl.constexpr = gl.BlockedLayout(
        [WORLD, 1, 2], [1, 1, 32], [1, nw, 1], [2, 1, 0]
    )
    src = gl.arange(0, WORLD, gl.SliceLayout(1, gl.SliceLayout(2, L3)))[:, None, None]
    k = gl.arange(0, TOP_K, gl.SliceLayout(0, gl.SliceLayout(2, L3)))[None, :, None]
    j = gl.arange(0, COMB_COLS // 2, gl.SliceLayout(0, gl.SliceLayout(1, L3)))[
        None, None, :
    ]
    L2: gl.constexpr = gl.SliceLayout(0, L3)
    # The gains load before the poll: a load after a poll would start only
    # when the poll returns.
    jj = gl.arange(0, COMB_COLS // 2, gl.SliceLayout(0, L2))
    c = task * COMB_COLS + 2 * jj
    gain_lo = gl.load(pen_gain + c)
    gain_hi = gl.load(pen_gain + c + 1)
    (got,) = mb.poll_many(
        ("rr",), (((src * TOP_K + k) * POOLED + task * COMB_COLS) // 2 + j,)
    )
    mb.stamp("comb1", trace.READY)
    # The unpool weights stream during the rest of comb1 and comb2's wait
    # for every comb1 task's sums; issued before the rr poll, they slowed
    # the peers' rr stores that the poll waits for.
    if up_active:
        unpool_issue(up_desc, up_ring, up_task)
    lo_all = _lo(got)
    hi_all = _hi(got)
    # The rank order of the regular path's reduction: 0, then 1, ...
    lo = gl.zeros([TOP_K, COMB_COLS // 2], gl.float32, L2)
    hi = gl.zeros([TOP_K, COMB_COLS // 2], gl.float32, L2)
    for p in gl.static_range(WORLD):
        lo += gl.sum(gl.where(src == p, lo_all, 0.0), axis=0)
        hi += gl.sum(gl.where(src == p, hi_all, 0.0), axis=0)
    lo = lo.to(gl.bfloat16).to(gl.float32) * gain_lo[None, :]
    hi = hi.to(gl.bfloat16).to(gl.float32) * gain_hi[None, :]
    ssq = gl.sum(lo * lo + hi * hi, axis=1)  # [8 routes]
    kk = gl.arange(0, TOP_K, gl.SliceLayout(1, L2))
    word = ssq.to(gl.int32, bitcast=True)
    mb.put("ss3", task * TOP_K + kk, word)
    mb.stamp("comb1", trace.END)

    mb.stamp("comb2", trace.START)
    tl: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [nw, 1], [1, 0])
    rt = gl.arange(0, COMB_TASKS, gl.SliceLayout(1, tl))[:, None]
    kt = gl.arange(0, TOP_K, gl.SliceLayout(0, tl))[None, :]
    wl: gl.constexpr = gl.BlockedLayout([1], [32], [nw], [0])
    got_s, got_w = mb.poll_many(
        ("ss3", "route"), (rt * TOP_K + kt, TOP_K + gl.arange(0, TOP_K, wl))
    )
    mb.stamp("comb2", trace.READY)
    total = gl.sum(got_s.to(gl.float32, bitcast=True), axis=0)  # [8 routes]
    inv = gl.rsqrt(total / POOLED + POST_EPS)
    scale = gl.convert_layout(inv, gl.SliceLayout(1, L2)) * gl.convert_layout(
        got_w.to(gl.float32, bitcast=True), gl.SliceLayout(1, L2)
    )
    out_lo = gl.sum(lo * scale[:, None], axis=0)
    out_hi = gl.sum(hi * scale[:, None], axis=0)
    word = _bf16_word(out_lo, out_hi)
    mb.put("cmb", task * COMB_COLS // 2 + jj, word)
    mb.stamp("comb2", trace.END)


@gluon.jit
def unpool_ring(w, WORLD: gl.constexpr):
    """The weight descriptor and LDS ring of the CTA's unpool task.

    Args:
        w: This rank's post-expert projection rows, BF16 ``[owned(WORLD),
            4096]``, row-major.
    """
    OWNED: gl.constexpr = dims.owned(WORLD)
    desc = gemv.weight_descriptor(w, OWNED, POOLED, POOLED, GEMV_ROWS, UBK)
    return desc, gemv.weight_ring(desc, UBUFFERS)


@gluon.jit
def unpool_issue(desc, ring, task):
    """Issue the first weight tiles of unpool task ``task``."""
    gemv.prefetch(desc, ring, task // UKS * GEMV_ROWS, task % UKS * UK, UK // UBK)


@gluon.jit
def unpool_stage(
    mb, task, desc, ring, issued, PREFETCH: gl.constexpr, STAGE: gl.constexpr
):
    """Unpool task ``task``: owned hidden columns ``128 (task // 16) ..``
    over K part ``task % 16``, for every row.

    Args:
        desc, ring: :func:`unpool_ring`.
        issued: whether :func:`unpool_issue` already ran for ``task`` (in
            the CTA's comb1 task); otherwise it runs here.
        PREFETCH: prefetch the stage's code (:func:`icache.ahead`). Only a
            kernel that calls :func:`icache.pad` may: elsewhere the
            prefetch can reach past the code object and fault the launch,
            whether or not the kernel set ``MODE.SCALAR_PREFETCH_EN``.
    """
    WORLD: gl.constexpr = schedule.world(mb.plan)
    OWNED: gl.constexpr = dims.owned(WORLD)
    R: gl.constexpr = schedule.rows(mb.plan)
    mb.stamp(STAGE, trace.START)
    blk = task // UKS
    part = task % UKS
    n0 = blk * GEMV_ROWS
    k0 = part * UK
    if not issued:
        unpool_issue(desc, ring, task)
    # The stage's code prefetch, after the branch rather than before it: a
    # block of only the prefetch and the branch is small enough for the
    # compiler to copy into the out-of-line exit of comb's last poll, which
    # it lays out after icache.pad, so the copy could prefetch past the code
    # (rows 1 and 2).
    if PREFETCH:
        icache.ahead()
    xs = gemv.row_buffer(UBK, UK // UBK)
    gemv.store_pair_rows(xs, mb, "cmb", k0)
    gemv.lds_barrier()
    mb.stamp(STAGE, trace.READY)
    acc = gemv.gemv(xs, desc, ring, n0, k0)
    mb.stamp(STAGE, trace.COMPUTED)
    # The partial sums go out in whole lines (gemv.line_layout).
    acc = gl.convert_layout(acc, gemv.line_layout(gl.num_warps()))
    r, c = gemv.result_indices(acc)
    mb.put(
        "up",
        mb.row_offset(gl.minimum(r, R - 1))[:, None] + part * OWNED + n0 + c[None, :],
        acc.to(gl.int32, bitcast=True),
        mask=(r < R)[:, None] & (c >= 0)[None, :],
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wait_unpool(mb):
    """Wave 0 waits for the last row of 32 unpool tasks, spread over the
    column blocks and K parts, then the CTA meets at a barrier: a throttle
    for work that should not compete with unpool's weight stream."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    OWNED: gl.constexpr = dims.owned(WORLD)
    UNPOOL_TASKS: gl.constexpr = unpool_tasks(WORLD)
    R: gl.constexpr = schedule.rows(mb.plan)
    lanes = gl.arange(0, 32 * gl.num_warps(), mailbox.lane_layout(gl.num_warps()))
    t = (lanes % 32) * (UNPOOL_TASKS // 32) + lanes % (UNPOOL_TASKS // 32)
    mb.row(R - 1).pre_poll("up", t % UKS * OWNED + t // UKS * GEMV_ROWS + GEMV_ROWS - 1)


@gluon.jit
def unr_stage(
    mb, task, post_gain, alpha, beta, RANK: gl.constexpr, STAGE: gl.constexpr
):
    """unr task ``task``: owned hidden columns ``128 (task % 16) ..`` of row
    ``task // 16``.

    Args:
        post_gain: FP32 ``bf16(w + 1)`` of the post-FFN norm, all 8192
            columns.
        alpha: FP32 residual-gate coefficient of the FFN, owned columns.
        beta: FP32 residual-gate coefficient of the FFN, all 8192 columns.
    """
    WORLD: gl.constexpr = schedule.world(mb.plan)
    OWNED: gl.constexpr = dims.owned(WORLD)
    BLOCKS: gl.constexpr = blocks(WORLD)
    mb.stamp(STAGE, trace.START)
    row, blk, _ = schedule.row_task(mb.plan, task, BLOCKS)
    mb = mb.row(row)
    nw: gl.constexpr = gl.num_warps()
    # [K part, column pair, 2]: the parts over the waves, a pair's two
    # values in a thread.
    L3: gl.constexpr = gl.BlockedLayout([2, 1, 2], [1, 32, 1], [nw, 1, 1], [2, 1, 0])
    s = gl.arange(0, UKS, gl.SliceLayout(1, gl.SliceLayout(2, L3)))[:, None, None]
    jp = gl.arange(0, GEMV_ROWS // 2, gl.SliceLayout(0, gl.SliceLayout(2, L3)))
    e = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(1, L3)))[None, None, :]
    col = blk * GEMV_ROWS + 2 * jp[None, :, None] + e
    P: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, L3))
    j = gl.arange(0, GEMV_ROWS // 2, P)
    c = blk * GEMV_ROWS + 2 * j  # owned column of a pair's low value
    post_lo = gl.load(post_gain + RANK * OWNED + c)
    post_hi = gl.load(post_gain + RANK * OWNED + c + 1)
    b_lo = gl.load(beta + RANK * OWNED + c)
    b_hi = gl.load(beta + RANK * OWNED + c + 1)
    a_lo = gl.load(alpha + c)
    a_hi = gl.load(alpha + c + 1)
    # tail2 publishes hp independently of unpool. Send alpha * h' as soon as
    # hp is ready. out checks each word's tag, so p and sums can follow
    # separately.
    gl.static_assert(nw % WORLD == 0)
    ul: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [WORLD, nw // WORLD], [1, 0])
    dst = gl.arange(0, WORLD, gl.SliceLayout(1, ul))[:, None]
    hc0 = RANK * OWNED + blk * GEMV_ROWS  # the block's first hidden column
    hp_lo, hp_hi = mb.poll_many(("hp", "hp"), (c, c + 1))
    ah_lo = a_lo * hp_lo.to(gl.float32, bitcast=True)
    ah_hi = a_hi * hp_hi.to(gl.float32, bitcast=True)
    s_ah = gl.sum(ah_lo * ah_lo + ah_hi * ah_hi, axis=0)
    # alpha h' in column order: a pair's low value, then its high one.
    ah = gl.reshape(gl.join(ah_lo, ah_hi), [GEMV_ROWS])
    v = gl.arange(0, GEMV_ROWS, gl.SliceLayout(0, ul))[None, :]
    ahw = gl.convert_layout(ah.to(gl.int32, bitcast=True), gl.SliceLayout(0, ul))
    mb.put_peers(
        "ffn",
        dst,
        AH_AT + hc0 + v + gl.zeros_like(dst),
        ahw[None, :] + gl.zeros_like(dst),
    )
    (got,) = mb.poll_many(("up",), (s * OWNED + col,))
    mb.stamp(STAGE, trace.READY)
    total = gl.sum(got.to(gl.float32, bitcast=True), axis=0)  # [pair, 2]
    lo, hi = gl.split(total)
    p_lo = gl.convert_layout(lo, P).to(gl.bfloat16).to(gl.float32)
    p_hi = gl.convert_layout(hi, P).to(gl.bfloat16).to(gl.float32)
    p_word = _bf16_word(p_lo, p_hi)
    y_lo = p_lo * post_lo
    y_hi = p_hi * post_hi
    by_lo = b_lo * y_lo
    by_hi = b_hi * y_hi
    s_y = gl.sum(y_lo * y_lo + y_hi * y_hi, axis=0)
    s_by = gl.sum(by_lo * by_lo + by_hi * by_hi, axis=0)
    s_x = gl.sum(ah_lo * by_lo + ah_hi * by_hi, axis=0)
    q = gl.arange(0, SUMS, gl.SliceLayout(0, ul))
    sums = gl.where(q == 0, s_y, gl.where(q == 1, s_by, gl.where(q == 2, s_x, s_ah)))
    mb.stamp(STAGE, trace.COMPUTED)
    # The puts go out as [rank, word]: each wave stores whole 128 B lines
    # of one rank's copy (a lane a pair), so no wave stores to several
    # ranks in turn and no store fills part of a line. In the pair layout
    # every wave holds every value, so one wave would issue them all.
    WORDS: gl.constexpr = GEMV_ROWS // 2
    w = gl.arange(0, WORDS, gl.SliceLayout(0, ul))[None, :]
    pw = gl.convert_layout(p_word, gl.SliceLayout(0, ul))[None, :] + gl.zeros_like(dst)
    mb.put_peers("ffn", dst, hc0 // 2 + w + gl.zeros_like(dst), pw)
    mb.put_peers(
        "ffn",
        dst,
        SUMS_AT + (RANK * BLOCKS + blk) * SUMS + q[None, :] + gl.zeros_like(dst),
        sums.to(gl.int32, bitcast=True)[None, :] + gl.zeros_like(dst),
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def out_stage(
    mb,
    task,
    post_gain,
    beta,
    in_gain,
    a_out,
    h_next,
    STAGE: gl.constexpr,
    tap=None,
    tap_row=0,
):
    """Out task ``task``: next attention input values ``512 (task % 16) ..``
    of row ``task // 16`` to ``a_out`` (BF16 ``[rows, 8192]``), from every
    rank's ``ffn``. The residual ``h''`` of the same columns goes to
    ``h_next`` (FP32 ``[rows, 8192]``): every rank holds whole rows, which
    the next launch's attention tail reads. With ``tap`` (a draft's tap: BF16,
    row ``r`` at ``tap + r tap_row``), ``bf16(h'')`` of the same columns goes
    there too, on every rank.

    Args:
        post_gain: FP32 ``bf16(w + 1)`` of the post-FFN norm, all 8192
            columns.
        beta: FP32 residual-gate coefficient of the FFN, all 8192 columns.
        in_gain: FP32 ``bf16(w + 1)`` of the next layer's input norm, all
            8192 columns.
    """
    WORLD: gl.constexpr = schedule.world(mb.plan)
    BLOCKS: gl.constexpr = blocks(WORLD)
    mb.stamp(STAGE, trace.START)
    row, task, _ = schedule.row_task(mb.plan, task, OUT_TASKS)
    mb = mb.row(row)
    nw: gl.constexpr = gl.num_warps()
    lanes: gl.constexpr = gl.BlockedLayout([1], [32], [nw], [0])
    WORDS: gl.constexpr = HIDDEN // 2 // OUT_TASKS
    i = task * WORDS + gl.arange(0, WORDS, lanes)
    c = 2 * i
    post_lo = gl.load(post_gain + c)
    post_hi = gl.load(post_gain + c + 1)
    b_lo = gl.load(beta + c)
    b_hi = gl.load(beta + c + 1)
    in_lo = gl.load(in_gain + c)
    in_hi = gl.load(in_gain + c + 1)
    # One wave per (half of the 64 blocks, statistic). Keep block order
    # within each wave and poll the columns in the same round trip.
    gl.static_assert(WORLD * BLOCKS == 64 and nw == 2 * SUMS)
    t = gl.arange(0, 256, lanes)
    part = (t // 128) * 32 + t % 32
    stat = (t // 32) % SUMS
    sums_at = SUMS_AT + part * SUMS + stat
    sums, pw, ah_lo, ah_hi = mb.poll_many(
        ("ffn", "ffn", "ffn", "ffn"),
        (sums_at, i, AH_AT + c, AH_AT + c + 1),
    )
    mb.stamp(STAGE, trace.READY)
    # Exchange just eight FP32 partials. Each lane gets all four sums
    # of one half before the final addition across neighboring lanes.
    values = gl.reshape(sums.to(gl.float32, bitcast=True), [2, SUMS, 32])
    partials = gl.sum(values, axis=2)
    both = gl.convert_layout(partials, sums_layout(nw))
    inv, inv2 = norm_scales(both.to(gl.int32, bitcast=True))
    y_lo = _lo(pw) * post_lo
    y_hi = _hi(pw) * post_hi
    h_lo = gl.fma(b_lo, y_lo * inv, ah_lo.to(gl.float32, bitcast=True))
    h_hi = gl.fma(b_hi, y_hi * inv, ah_hi.to(gl.float32, bitcast=True))
    if tap is None:
        word = _bf16_word(h_lo * inv2 * in_lo, h_hi * inv2 * in_hi)
    else:
        # The tap's uses of h'' change instruction selection: the compiler
        # then fuses the last multiply into the conversion. Rounding the
        # FP32 products by integer arithmetic cannot fuse, and rounds as the
        # untapped build's conversion does (nearest, ties to even), so a_out
        # (and qnext's rows) stay bitwise equal to that build's.
        word = _bf16_word_of_stored(h_lo * inv2 * in_lo, h_hi * inv2 * in_hi)
    gl.store(
        a_out.to(gl.pointer_type(gl.int32), bitcast=True) + row * (HIDDEN // 2) + i,
        word,
    )
    if schedule.has_stage(mb.plan, "qnext"):
        # The launch's own qnext reads the rows here, not from a_out: a CTA
        # never reads another CTA's plain store of the same launch.
        mb.put("anx", i, word)
    # The same arithmetic on every rank: the ranks' rows agree.
    at = h_next + row * HIDDEN + c
    gl.store(at, h_lo)
    gl.store(at + 1, h_hi)
    if tap is not None:
        # bf16 of h_next's stored FP32 values, as the regular capture
        # rounds them: a conversion here would fuse into the FMA above and
        # round the exact h'' instead.
        t_at = tap + row.to(gl.int64) * tap_row
        gl.store(
            t_at.to(gl.pointer_type(gl.int32), bitcast=True) + i,
            _bf16_word_of_stored(h_lo, h_hi),
        )
    mb.stamp(STAGE, trace.END)
