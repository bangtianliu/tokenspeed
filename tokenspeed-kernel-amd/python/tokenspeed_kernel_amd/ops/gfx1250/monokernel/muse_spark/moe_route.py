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
"""Expert routing of one Muse Spark rank.

The gfx950 module (``ops/gfx950/monokernel/muse_spark/moe_route.py``) on
gfx1250, for a group of ``world`` ranks. Rank ``r`` holds ``h'`` only for
its ``owned`` columns (2048 at TP4, 1024 at TP8), so it takes those columns
of the FP32 router weight (2 MiB at TP4) and every rank adds the ``world``
partial logits. ``h' = beta b inv + alpha h`` is linear in the
post-attention norm's ``inv``: the router multiplies ``beta b g`` and
``alpha h g``, and top-8 applies ``inv`` and the pre-FFN scale ``s``, so
the router waits for neither norm exchange, only for ``b``, which it sums
itself from the ranks' o_proj partials (``red``) in rank order.

* router, 32 tasks of 8 experts (past one row, 32 per 2 rows up to 8 rows
  and per 4 rows past, a pair of rows at a time): this
  rank's partial logits of ``alpha h g`` (at once) and of ``beta b g``,
  put into every rank's ``lg2`` and ``lg`` slots of this rank.
* topk, 1 task per row: the rank-order sum of ``inv lg + lg2`` times ``s``
  times ``output_multiplier``, the sigmoid scores, and the 8 experts of the
  largest ``score + bias``, a tie to the lowest id. The weights are the
  bias-free scores of the 8 divided by their sum. Published in ``route``
  as 8 ids, then 8 FP32 weights.

gfx950's top-8 is wave64 DPP asm. Here each pass is one wave reduction:
a choice and its expert pack into one int64 key, the choice's bits in
signed-integer order above ``255 - id``, so the maximum key is the largest
choice and, among equal choices, the lowest id.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import gemv, trace
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import dims
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.attn_tail import (
    norm_scales,
    row_tail_tasks,
    sums_index,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.dims import (
    EXPERTS,
    HIDDEN,
)

TOP_K = gl.constexpr(8)
ROUTER_ROWS = gl.constexpr(8)  # experts a router task
ROUTER_TASKS = gl.constexpr(EXPERTS // ROUTER_ROWS)  # 32
ROW_PAIR = gl.constexpr(2)  # token rows a router pass serves past one row


@gluon.constexpr_function
def router_rows(rows):
    """Token rows a router task serves past one row, in ROW_PAIR passes: 2
    up to 8 rows, 4 past (the router's tasks then fit CTAs 0 .. 127, beside
    the tail's; see layer._tail_and_route)."""
    return 2 if rows <= 8 else 4


ROUTER_SCALE = gl.constexpr(0.17677669529663687)  # output_multiplier
LOWEST_CHOICE = gl.constexpr(-3.4028234663852886e38)  # -FLT_MAX

PEERS = ("lg2",)


def sentinels(world: int) -> tuple[tuple[str, int], ...]:
    # FP32 partial logits [source rank][expert] of beta b: on topk's critical
    # path, so they go as sentinel words (no tag to compare, half the bytes
    # of tagged pairs, no flag round trip).
    return (("lg", dims.check_world(world) * int(EXPERTS)),)


def regions(world: int) -> tuple[tuple[str, int], ...]:
    return (
        # FP32 partial logits [source rank][expert] of alpha h
        ("lg2", dims.check_world(world) * int(EXPERTS)),
        ("route", 2 * int(TOP_K)),  # int32 ids, then FP32 weights
    )


def stages(bases: dict[str, int], rows: int) -> tuple[Stage, ...]:
    """Router and topk of ``rows`` token rows, placed by ``bases``."""
    router, topk = placement(bases, ("router", "topk"))
    return (
        Stage(
            "router",
            int(ROUTER_TASKS) * (1 if rows == 1 else -(-rows // router_rows(rows))),
            router,
            reads=("red",),
            writes=("lg", "lg2"),
        ),
        Stage("topk", rows, topk, reads=("lg", "lg2", "ss1"), writes=("route",)),
    )


@gluon.jit
def _owned_b(mb, row, src, j, RANK: gl.constexpr):
    """``b`` of the rank's owned columns ``2 j`` and ``2 j + 1`` (FP32 of the
    BF16 rounding) of rows ``row``: the ranks' o_proj partials in ``red``
    (``src`` along the axis before ``j``) summed in rank order, as
    ``attn_tail.tail_stages`` sums them. Returns ``(lo, hi)`` without the
    ``src`` axis."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    OWNED: gl.constexpr = dims.owned(WORLD)
    (got,) = mb.poll_many(
        ("red",), (mb.row_offset(row) + src * (HIDDEN // 2) + RANK * (OWNED // 2) + j,)
    )
    lo_all = (got << 16).to(gl.float32, bitcast=True)
    hi_all = (got & -65536).to(gl.float32, bitcast=True)
    AX: gl.constexpr = len(got.shape) - 2
    # tail1 starts from zeros; 0 + x is x (and +0 for -0), so rank 0's term
    # starts the sum here.
    lo = gl.sum(gl.where(src == 0, lo_all, 0.0), axis=AX)
    hi = gl.sum(gl.where(src == 0, hi_all, 0.0), axis=AX)
    for p in gl.static_range(1, WORLD):
        lo += gl.sum(gl.where(src == p, lo_all, 0.0), axis=AX)
        hi += gl.sum(gl.where(src == p, hi_all, 0.0), axis=AX)
    return lo.to(gl.bfloat16).to(gl.float32), hi.to(gl.bfloat16).to(gl.float32)


@gluon.jit
def router_stage(
    mb, task, w, pre_gain, h, alpha, beta, RANK: gl.constexpr, STAGE: gl.constexpr
):
    """Router task ``task``: experts ``8 (task % 32) ..`` of one row, or of
    rows ``n (task // 32) ..`` of several (``n``: :func:`router_rows`).

    Args:
        w: This rank's router columns, FP32 ``[256, owned(world)]``.
        pre_gain: FP32 ``bf16(w + 1)`` of the pre-FFN norm, all 8192 columns.
        h, alpha, beta: The FP32 residual rows ``[rows, 8192]`` and
            residual-gate coefficients (as tail_stages takes them); the
            router reads the rank's owned columns.
    """
    WORLD: gl.constexpr = schedule.world(mb.plan)
    OWNED: gl.constexpr = dims.owned(WORLD)
    mb.stamp(STAGE, trace.START)
    # The owned columns: the router weight holds those.
    pre_gain = pre_gain + RANK * OWNED
    h = h + RANK * OWNED
    alpha = alpha + RANK * OWNED
    beta = beta + RANK * OWNED
    if schedule.rows(mb.plan) == 1:
        _router_row(mb, task, w, pre_gain, h, alpha, beta, RANK, STAGE)
    else:
        _router_rows(mb, task, w, pre_gain, h, alpha, beta, RANK, STAGE)
    mb.stamp(STAGE, trace.COMPUTED)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _router_row(
    mb, task, w, pre_gain, h, alpha, beta, RANK: gl.constexpr, STAGE: gl.constexpr
):
    """:func:`router_stage` of one row. The waves split the columns."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    OWNED: gl.constexpr = dims.owned(WORLD)
    nw: gl.constexpr = gl.num_warps()
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [1, nw], [1, 0])
    e = task * ROUTER_ROWS + gl.arange(0, ROUTER_ROWS, gl.SliceLayout(1, wl))
    k = gl.arange(0, OWNED, gl.SliceLayout(0, wl))
    weights = gl.load(w + e[:, None] * OWNED + k[None, :])
    gain = gl.load(pre_gain + k)
    ahg = gl.load(alpha + k) * gl.load(h + k) * gain
    bg = gl.load(beta + k) * gain
    word2 = gl.sum(weights * ahg[None, :], axis=1).to(gl.int32, bitcast=True)
    for p in gl.static_range(WORLD):
        mb.put_peer(
            "lg2", dims.remote_first_peer(p, RANK, WORLD), RANK * EXPERTS + e, word2
        )
    # b of each column in the columns' own layout: every column polls its
    # pair of red and takes its half.
    src = gl.arange(0, WORLD, gl.SliceLayout(1, wl))[:, None]
    lo, hi = _owned_b(mb, 0, src, k[None, :] // 2, RANK)
    mb.stamp(STAGE, trace.READY)
    v = gl.where(k % 2 == 0, lo, hi) * bg
    word = gl.sum(weights * v[None, :], axis=1).to(gl.int32, bitcast=True)
    lg_at = mb.sentinel_row("lg", 0) + RANK * EXPERTS + e
    for p in gl.static_range(WORLD):
        mb.store_sentinel_peer_once(
            "lg",
            dims.remote_first_peer(p, RANK, WORLD),
            lg_at,
            word,
            gl.full_like(e, 1),
            ROUTER_ROWS,
        )


@gluon.jit
def _router_rows(
    mb, task, w, pre_gain, h, alpha, beta, RANK: gl.constexpr, STAGE: gl.constexpr
):
    """:func:`router_stage` of :func:`router_rows` rows: a pair of rows at
    a time (:func:`_router_pair`), the weights loaded once. The
    waves split the experts (one each) and the lanes the columns, so a
    row's sum stays within a wave."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    OWNED: gl.constexpr = dims.owned(WORLD)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = ROW_PAIR
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(nw == ROUTER_ROWS, "one expert a wave")
    first = (task // ROUTER_TASKS) * router_rows(R)
    task = task % ROUTER_TASKS
    wl: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [nw, 1], [1, 0])
    e = task * ROUTER_ROWS + gl.arange(0, ROUTER_ROWS, gl.SliceLayout(1, wl))
    k = gl.arange(0, OWNED, gl.SliceLayout(0, wl))
    weights = gl.load(w + e[:, None] * OWNED + k[None, :])
    if router_rows(R) == RP:
        # For one pair, allocate the b buffer after READY.
        _router_pair(
            mb, first, weights, e, k, pre_gain, h, alpha, beta, None, True, RANK, STAGE
        )
    else:
        flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        b_smem = gl.allocate_shared_memory(gl.float32, [RP * OWNED], flat)
        # A runtime loop: unrolled, the second pass's loads were hoisted
        # into the first (VGPRs 330 -> 512 at 16 rows).
        for q in range(router_rows(R) // RP):
            if q > 0:
                # The waves are done reading the last pair's b.
                gemv.lds_barrier()
            _router_pair(
                mb,
                first + q * RP,
                weights,
                e,
                k,
                pre_gain,
                h,
                alpha,
                beta,
                b_smem,
                q == 0,
                RANK,
                STAGE,
            )


@gluon.jit
def _router_pair(
    mb,
    first,
    weights,
    e,
    k,
    pre_gain,
    h,
    alpha,
    beta,
    b_smem,
    STAMP,
    RANK: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Rows ``first`` and ``+ 1`` of :func:`_router_rows`: their logits to
    every rank's ``lg2`` and ``lg``. The rows' b goes through ``b_smem``
    once (``b_smem``, or None: a buffer of its own). The gain products
    are loaded a pass (held across both passes they spill at 16 rows).
    ``STAMP``: stamp READY once the b words landed."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    OWNED: gl.constexpr = dims.owned(WORLD)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = ROW_PAIR
    nw: gl.constexpr = gl.num_warps()
    wl: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [nw, 1], [1, 0])
    col = gl.arange(0, RP, gl.SliceLayout(0, wl))[None, :]
    gain = gl.load(pre_gain + k)
    ag = gl.load(alpha + k) * gain
    bg = gl.load(beta + k) * gain
    at = mb.row_offset(first + col) + RANK * EXPERTS + e[:, None]
    put = (first + col < R) & (e[:, None] >= 0)
    lg2 = gl.zeros([ROUTER_ROWS, RP], gl.float32, wl)
    for r in gl.static_range(RP):
        ahg = ag * gl.load(h + gl.minimum(first + r, R - 1) * HIDDEN + k)
        lg2 = gl.where(col == r, gl.sum(weights * ahg[None, :], axis=1)[:, None], lg2)
    # The puts go out from a compact layout (a value a lane).
    cl: gl.constexpr = gl.BlockedLayout([1, 1], [16, 2], [nw, 1], [1, 0])
    at_c = gl.convert_layout(at, cl)
    put_c = gl.convert_layout(put, cl)
    word2 = gl.convert_layout(lg2.to(gl.int32, bitcast=True), cl)
    for p in gl.static_range(WORLD):
        mb.put_peer(
            "lg2", dims.remote_first_peer(p, RANK, WORLD), at_c, word2, mask=put_c
        )
    bl: gl.constexpr = gl.BlockedLayout([1, 1, 1], [1, 1, 32], [1, 1, nw], [2, 1, 0])
    br = gl.arange(0, RP, gl.SliceLayout(1, gl.SliceLayout(2, bl)))[:, None, None]
    bs = gl.arange(0, WORLD, gl.SliceLayout(0, gl.SliceLayout(2, bl)))[None, :, None]
    bj = gl.arange(0, OWNED // 2, gl.SliceLayout(0, gl.SliceLayout(1, bl)))[
        None, None, :
    ]
    lo, hi = _owned_b(mb, gl.minimum(first + br, R - 1), bs, bj, RANK)
    if STAMP:
        mb.stamp(STAGE, trace.READY)
    if b_smem is None:
        flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        b_smem = gl.allocate_shared_memory(gl.float32, [RP * OWNED], flat)
    b_smem.store(gl.reshape(gl.join(lo, hi), [RP * OWNED]))
    gemv.lds_barrier()
    lg = gl.zeros([ROUTER_ROWS, RP], gl.float32, wl)
    for r in gl.static_range(RP):
        v = b_smem.slice(r * OWNED, OWNED).load(gl.SliceLayout(0, wl)) * bg
        lg = gl.where(col == r, gl.sum(weights * v[None, :], axis=1)[:, None], lg)
    word = gl.convert_layout(lg.to(gl.int32, bitcast=True), cl)
    lg_at = gl.convert_layout(
        mb.sentinel_row("lg", first + col) + RANK * EXPERTS + e[:, None], cl
    )
    N: gl.constexpr = ROUTER_ROWS * RP
    flat_at = gl.reshape(lg_at, [N])
    flat_word = gl.reshape(word, [N])
    flat_put = gl.reshape(put_c.to(gl.int32), [N])
    for p in gl.static_range(WORLD):
        mb.store_sentinel_peer_once(
            "lg",
            dims.remote_first_peer(p, RANK, WORLD),
            flat_at,
            flat_word,
            flat_put,
            N,
        )


@gluon.jit
def _finite_choice(choice):
    """``choice`` with its non-finite low values (NaN, -inf) clamped to
    -FLT_MAX, so the top-8 always picks 8 distinct experts."""
    return gl.where(choice >= LOWEST_CHOICE, choice, LOWEST_CHOICE)


# Below every key: a removed pick never comes back.
REMOVED = gl.constexpr(-9223372036854775808)


@gluon.jit
def _choice_keys(choice, ids):
    """int64 keys whose signed order is ``choice``'s, then the lower id: the
    FP32 bits in signed-integer order (a negative value's magnitude bits
    flipped) above ``255 - id``."""
    # + 0.0 maps -0.0 to +0.0: equal choices, as a float compare has them.
    bits = (choice + 0.0).to(gl.int32, bitcast=True)
    ordered = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    return (ordered.to(gl.int64) << 32) | (EXPERTS - 1 - ids).to(gl.int64)


@gluon.jit
def top8(choice, score, ew, slot):
    """The 8 experts of the largest finite ``choice`` (``ew``: the experts,
    every wave holding all of them), a tie to the lowest id. Returns their
    ids and ``score`` values in lanes ``slot`` 0 .. 7 (``slot``'s layout),
    and the scores' total in the pairwise order of a lane butterfly."""
    keys = _choice_keys(choice, ew)
    ids = gl.zeros_like(slot)
    picked = gl.zeros(slot.shape, gl.float32, slot.type.layout)
    values = ()
    for k in gl.static_range(TOP_K):
        best = gl.max(keys, axis=0)
        pick = (EXPERTS - 1 - (best & 0xFFFF)).to(gl.int32)
        hit = ew == pick
        value = gl.sum(gl.where(hit, score, 0.0), axis=0)
        keys = gl.where(hit, REMOVED, keys)
        ids = gl.where(slot == k, pick, ids)
        picked = gl.where(slot == k, value, picked)
        values += (value,)
    p = values
    total = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]))
    return ids, picked, total


@gluon.jit
def topk_stage(mb, task, bias, STAGE: gl.constexpr):
    """The top-8 of row ``task``'s summed logits (``bias``: FP32 ``[256]``)."""
    WORLD: gl.constexpr = schedule.world(mb.plan)
    mb.stamp(STAGE, trace.START)
    mb = mb.row(task)
    nw: gl.constexpr = gl.num_warps()
    ll: gl.constexpr = gl.BlockedLayout([WORLD, 1], [1, 32], [1, nw], [0, 1])
    src = gl.arange(0, WORLD, gl.SliceLayout(1, ll))
    e = gl.arange(0, EXPERTS, gl.SliceLayout(0, ll))
    # Every wave holds all 256 experts (8 a lane), so each pass reduces
    # within a wave: no LDS round trip and barrier per pass.
    wl: gl.constexpr = gl.BlockedLayout([EXPERTS // 32], [32], [nw], [0])
    ew = gl.arange(0, EXPERTS, wl)
    bias_w = gl.load(bias + ew)  # before the poll, not after it
    at = src[:, None] * EXPERTS + e[None, :]
    # The alpha h part goes out at the router's start: poll it first, alone.
    (got2,) = mb.poll_many(("lg2",), (at,))
    parts2 = got2.to(gl.float32, bitcast=True)
    h_parts = ()
    for p in gl.static_range(WORLD):
        h_parts += (gl.sum(gl.where(src[:, None] == p, parts2, 0.0), axis=0),)
    ss = mb.poll("ss1", sums_index(row_tail_tasks(mb.plan), nw))
    got = mb.poll_sentinel("lg", mb.sentinel_row("lg", task) + at)
    mb.stamp(STAGE, trace.READY)
    inv, s = norm_scales(ss)
    parts = got.to(gl.float32, bitcast=True)
    logit = gl.zeros([EXPERTS], gl.float32, gl.SliceLayout(0, ll))
    for p in gl.static_range(WORLD):
        mine = src[:, None] == p
        logit += gl.fma(gl.sum(gl.where(mine, parts, 0.0), axis=0), inv, h_parts[p])
    logit = gl.convert_layout(logit * s, wl)
    # An exact division: the scores decide which experts a near tie picks.
    score = 1.0 / (1.0 + gl.exp(-(logit * ROUTER_SCALE)))
    one: gl.constexpr = gl.BlockedLayout([1], [32], [nw], [0])
    slot = gl.arange(0, 32 * nw, one)
    ids, picked, total = top8(_finite_choice(score + bias_w), score, ew, slot)
    first = slot < TOP_K
    # The experts stages read only the ids: publish them first.
    mb.put("route", slot, ids, mask=first)
    weight = picked / gl.where(total == 0.0, 1.0, total)
    mb.stamp(STAGE, trace.COMPUTED)
    mb.put("route", TOP_K + slot, weight.to(gl.int32, bitcast=True), mask=first)
    mb.stamp(STAGE, trace.END)
