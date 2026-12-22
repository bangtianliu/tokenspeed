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
"""One Muse Spark decode layer (MXFP4 experts) of one rank of a TP group of
``world`` ranks (4 or 8: ``layer_plan``) as one persistent launch on
gfx1250.

Rank ``r`` owns hidden columns ``owned r ..`` (2048 at TP4, 1024 at TP8): it keeps that slice of the
FP32 residual, and every rank keeps the whole BF16 attention input. The
stages, in the order a CTA runs its tasks (see each module):

* attention: qkvg, gate, head, attn, merge (``qkvg``, ``attention``);
* output projection and attention tail: oproj, tail1, tail2 (``attn_tail``);
* routing and pooler: router, topk, pool, pred (``moe_route``, ``moe_pool``);
* experts: slt, xq, ex1, ex2 (``moe_experts``);
* combine, post-expert projection and boundary: comb1, comb2, unpool, unr,
  out (``moe_tail``).

Every task polls only stages earlier in that order, on any CTA of any rank,
so the grid cannot deadlock whatever the placement; the placement decides
how long a task's CTA waits behind its earlier tasks. The peer regions'
copy of a launch is ``layer & 1``, so consecutive layers alternate copies.

This first composition places the stages for one decode row; the
gfx950 layer's measured placements (``BASES`` there), the next-layer
projection (qnext), the weight and code warm stages and the draft tap are
not ported yet.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, stuck
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import icache, mailbox, trace
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import (
    attention,
    attn_tail,
    dims,
    moe_experts,
    moe_pool,
    moe_route,
    moe_tail,
    qkvg,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.dims import HIDDEN

GRID = 256
WAVES = 8
MAX_ROWS = 16
# Rows of a launch's stuck-poll record buffer: a record per wave of the
# layer's CTAs, then the header.
STUCK_ROWS = stuck.buffer_rows(GRID, WAVES)
WINDOW = attention.WINDOW

BASES = {
    "qkvg": 0,
    "gate": 80,
    "head": 144,
    "attn": 0,
    "merge": 160,
    "oproj": 0,
    "tail": 64,
    "router": 96,
    "topk": 128,
    "pool": 144,
    "pred": 208,
    "slt": 255,
    "xq": 224,
    "ex1": 0,
    "ex2": 0,
    "comb": 128,
    "unpool": 0,
    "unr": 0,
    "out": 64,
}


# Several rows: the attention tail's tasks (16 a row) and the router's (32 a
# pair of rows) would share CTAs 96-191 under BASES, and a CTA runs its
# stages in order, so the router would wait for the tail on its CTA although
# its input (the o_proj sums) is ready ~10 us earlier. The router takes the
# o_proj CTAs instead (o_proj ends before its sums arrive), the tail the
# upper half.
# The slot table and xq run on CTAs that are free when their inputs land:
# slt on a router CTA past topk's (under BASES it queued behind a pred task,
# ~12 us after topk; a router CTA's own task ends before the route can),
# xq on the pool CTAs, which finish before pred's rows arrive.
# pred takes the tail CTAs and topk the router's: at 16 rows, 80 of the 128
# pred tasks sat on router CTAs and started only when the router's second
# row pair ended (~1.5 us after the pool's partials), and pred gates xq
# through the cross-rank cg hop. topk polls every router task's logits
# anyway, so a router CTA's own task ends before topk's inputs do.
VERIFY_BASES = {
    **BASES,
    "tail": 128,
    "router": 0,
    "topk": 0,
    "pred": 128,
    "slt": 16,
    "xq": 144,
}

# A launch that takes its q | k | v projection from the previous launch
# (proj_in) has no qkvg stage: its attention starts at once on CTAs 0 ..
# 127, so the gate tasks leave them for CTAs 192 .. 255. A launch that ends
# with the next layer's projection (qnext, 160 tasks of 256 KiB of weights)
# places it on CTAs 96 .. 255: their last earlier task is unpool, comb or
# ex2, and the out tasks after the qnext loads use little LDS. Before a
# full-attention layer, the launch also runs the first halves of the next
# layer's gate tasks (gnext, 64 tasks of 256 KiB) on CTAs 0 .. 63, the CTAs
# without a qnext task, and the next launch only the second halves
# (gatec): its full attention shares CTAs 192 .. 255 with the gate, and
# waited ~2.4 us behind the whole 512 KiB stream. Up to GATE_SPLIT_ROWS rows
# only: at 16 rows the attention, not the gate, ends last on those CTAs, and
# the split launch measured ~0.8 us slower (single GPU).
GATE_SPLIT_ROWS = 8
# The head tasks (4 a row) end before the gate's CTAs: attention polls
# head's q, k and v, so a head task queued behind a gate task (~9 us of
# weights) held every KV head's attention (at 16 rows under base 144,
# CTAs 192 .. 207 ran their gate task first).
HAND_OFF_GATE = 192
HAND_OFF_BASES = {
    **VERIFY_BASES,
    "gate": HAND_OFF_GATE,
    # Below the gate's CTAs at any group size: sized for the most KV heads
    # a rank (TP4's 4; TP8's 2 heads leave CTAs 160 .. 191 free).
    "head": HAND_OFF_GATE - max(dims.kv_heads_of(w) for w in dims.WORLDS) * MAX_ROWS,
    "qnext": 96,
    "gnext": 0,
}


def _tail_and_route(
    tail: tuple[Stage, ...], route: tuple[Stage, ...]
) -> tuple[Stage, ...]:
    """o_proj, the router, tail1, tail2, then topk. The router reads only
    o_proj's sums (``red``), as tail1 does. Its tasks (up to 128:
    moe_route.router_rows) take CTAs 0 .. 127 and the tail's 128 .. 255, so
    neither waits for the other's CTAs: with 2 rows a router task, 16 rows'
    256 router tasks also took CTAs 128 .. 255 and the tail, topk and the
    pooler started there only after them (~7 us after o_proj ended, C2
    served trace)."""
    (oproj, tail1, tail2), (router, topk) = tail, route
    return (oproj, router, tail1, tail2, topk)


def layer_plan(
    *,
    world: int,
    full: bool,
    rows: int,
    chain: int,
    proj_in: bool,
    proj_out: bool,
    next_full: bool,
) -> Plan:
    """The plan of one rank of a group of ``world`` ranks (``dims.WORLDS``)
    for a full-attention (``full``) or sliding-window layer of ``rows``
    token rows: requests of ``chain`` tokens each, 1 for decode,
    ``k + 1`` for a speculative verify of ``k`` draft tokens. ``proj_in``:
    the launch's q | k | v projection comes from the previous launch (no
    qkvg stage). ``proj_out``: the launch ends with the next layer's
    projection (qnext) and, when the next layer is ``next_full`` (up to
    ``GATE_SPLIT_ROWS`` rows), the first halves of its gate tasks (gnext). A full layer's ``proj_in``
    launch then runs only the second halves (gatec, on top of the gnext
    sums in ``proj_in``): the runtime passes ``proj_in`` to a full layer
    only from a launch that ran with ``proj_out`` and ``next_full``. Both
    past one row only."""
    dims.check_world(world)
    if not 1 <= rows <= MAX_ROWS or rows % chain:
        raise ValueError(
            f"a launch serves 1 to {MAX_ROWS} rows of requests of {chain}, got {rows}"
        )
    if (proj_in or proj_out) and rows == 1:
        raise ValueError("the projection hand-off serves launches past one row")
    splits = attention.FULL_SPLITS if full else attention.sliding_splits(rows, chain)
    # Both kinds of layer lay the regions out alike (sized for the full
    # layer's splits): consecutive launches of either kind share a scratch.
    regions = (
        qkvg.regions(world)
        + attention.regions(attention.FULL_SPLITS, world)
        + attn_tail.regions(world)
        + moe_route.regions(world)
        + moe_pool.regions(world)
        + moe_experts.regions(world)
        + moe_tail.regions(world)
    )
    b = BASES if rows == 1 else HAND_OFF_BASES if proj_in or proj_out else VERIFY_BASES
    stages = (
        qkvg.stages(
            {k: b[k] for k in ("qkvg", "gate")},
            not proj_in,
            proj_in and full and rows <= GATE_SPLIT_ROWS,
            world,
        )
        + attention.stages(
            {k: b[k] for k in ("head", "attn", "merge")},
            splits,
            rows,
            chain,
            not proj_in,
            world,
        )
        # Full layers keep o_proj whole: their attention holds a quarter of
        # the CTAs past the others, and the split costs registers.
        + _tail_and_route(
            attn_tail.stages(
                {k: b[k] for k in ("oproj", "tail")}, rows, 1 if full else 4
            ),
            moe_route.stages({k: b[k] for k in ("router", "topk")}, rows),
        )
        + moe_pool.stages({k: b[k] for k in ("pool", "pred")}, rows, world)
        + moe_experts.stages(
            {k: b[k] for k in ("slt", "xq", "ex1", "ex2")}, rows, world
        )
        + moe_tail.stages(
            {k: b[k] for k in ("comb", "unpool", "unr", "out")}, rows, proj_out, world
        )
        + (
            qkvg.next_stages(
                {k: b[k] for k in ("qnext", "gnext")},
                next_full and rows <= GATE_SPLIT_ROWS,
                world,
            )
            if proj_out
            else ()
        )
    )
    return Plan(
        grid=GRID,
        stages=stages,
        regions=regions,
        rows=rows,
        chain=chain,
        world=world,
        peers=attn_tail.PEERS
        + moe_route.PEERS
        + moe_pool.PEERS
        + moe_experts.PEERS
        + moe_tail.PEERS,
        # One sentinel layout for every row count: launches of any plan
        # share the scratch, and no other plan's region may alias these.
        sentinels=moe_route.sentinels(world),
        sentinel_rows=MAX_ROWS,
    )


@gluon.jit
def _unr_out(
    mb,
    post_gain,
    alpha2,
    beta2,
    in_gain,
    a_out,
    h_next,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
):
    """The CTA's unr and out tasks."""
    task, active = schedule.stage_task(PLAN, "unr")
    if active:
        icache.ahead()
        moe_tail.unr_stage(mb, task, post_gain, alpha2, beta2, RANK, "unr")
    task, active = schedule.stage_task(PLAN, "out")
    if active:
        icache.ahead()
        moe_tail.out_stage(mb, task, post_gain, beta2, in_gain, a_out, h_next, "out")


@gluon.jit
def layer_tail(
    mb,
    pen_gain,
    w_post,
    post_gain,
    alpha2,
    beta2,
    in_gain,
    a_out,
    h_next,
    proj_out,
    w_next,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
):
    """The CTA's tasks of the layer's tail: comb1 .. out and, with a qnext
    stage, the next layer's projection (``moe_tail``, ``qkvg``). A function
    of its own so that a single-GPU bench can run the tail alone."""
    u_task, u_active = schedule.stage_task(PLAN, "unpool")
    up_desc, up_ring = moe_tail.unpool_ring(w_post, schedule.world(PLAN))
    task, active = schedule.stage_task(PLAN, "comb1")
    if active:
        icache.ahead()
        moe_tail.comb_stages(
            mb, task, pen_gain, up_desc, up_ring, u_task, u_active, RANK
        )
    if u_active:
        # unpool_stage prefetches its code itself (see there).
        moe_tail.unpool_stage(mb, u_task, up_desc, up_ring, active, True, "unpool")
    if schedule.has_stage(PLAN, "qnext"):
        # The next layer's weight slices (a qnext or a gnext task, one LDS
        # ring) load while unr and out run. The gnext CTAs (0 .. 63) all run
        # an unr task and issue their stream after it: issued before, it
        # slowed their unr polls, and unr gates out (~2 us later end).
        q_task, q_active = schedule.stage_task(PLAN, "qnext")
        G_ON: gl.constexpr = schedule.has_stage(PLAN, "gnext")
        if G_ON:
            g_task, g_active = schedule.stage_task(PLAN, "gnext")
        else:
            g_task, g_active = schedule.stage_task(PLAN, "qnext")
        r_task, r_active = schedule.stage_task(PLAN, "unr")
        desc, ring = qkvg.qnext_ring(w_next, schedule.world(PLAN))
        if r_active:
            icache.ahead()
            moe_tail.unr_stage(mb, r_task, post_gain, alpha2, beta2, RANK, "unr")
        if q_active:
            # After unr, once unpool's outputs are in: issued right after the
            # CTA's own unpool task, the 42 MB slowed the late unpool tasks
            # (their tail was ~0.8 us longer), and unr waits for the last.
            # qnext's rows come ~8 us later, which the stream needs ~4 of.
            icache.ahead()
            moe_tail.wait_unpool(mb)
            qkvg.qnext_prefetch(mb, q_task, desc, ring, "qnext")
        if G_ON:
            if g_active:
                icache.ahead()
                qkvg.gnext_prefetch(mb, g_task, desc, ring, "gnext")
        task, active = schedule.stage_task(PLAN, "out")
        if active:
            icache.ahead()
            moe_tail.out_stage(
                mb, task, post_gain, beta2, in_gain, a_out, h_next, "out"
            )
        if q_active:
            icache.ahead()
            qkvg.qnext_finish(mb, q_task, desc, ring, proj_out, "qnext")
        if G_ON:
            if g_active:
                icache.ahead()
                qkvg.gnext_finish(mb, g_task, desc, ring, proj_out, "gnext")
    else:
        _unr_out(mb, post_gain, alpha2, beta2, in_gain, a_out, h_next, PLAN, RANK)


@gluon.constexpr_function
def _win_ok(win):
    """Whether ``win`` is a layer's window: 0 (full) or WINDOW (sliding)."""
    return int(win) in (0, WINDOW)


# The layer index changes every launch, and the page-table row stride with
# the request lengths: runtime values, so they never compile a new binary.
@gluon.jit(do_not_specialize=("layer", "table_stride"))
def gluon_muse_spark_layer_gfx1250(
    scratch,
    step,
    layer,
    bases,
    attn_ops,
    table_stride,
    moe_ops,
    expert_ops,
    proj_in,
    proj_out,
    w_next,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    WIN: gl.constexpr,
    ROPE: gl.constexpr,
    stuck_rec=None,
    trace_buf=None,
    tree_mask=None,
):
    """One decode step of one layer on rank ``RANK``.

    ``attn_ops``: (QKVG weight BF16 ``[qkvg_rows(world), 8192]``, attention input ``a``
    BF16 ``[rows, 8192]``, ``seq_len``, KV write slot, page table, K cache,
    V cache, cos / sin, o_proj weight, residual rows ``h`` FP32 ``[rows,
    8192]``, attention gate ``alpha``, ``beta`` and pre-FFN gain, all 8192
    columns).
    ``table_stride``: the page-table row stride.
    ``moe_ops``: (router weight, router bias, pooler rows, pre-expert gain,
    post-expert gain, post-expert projection rows, post-FFN gain, FFN gate
    ``alpha`` (owned), ``beta`` (all 8192 columns), next input gain (all
    8192 columns), residual output rows FP32 ``[rows, 8192]``, next
    attention input BF16 ``[rows, 8192]``). Every rank holds whole residual
    rows (:mod:`.attn_tail` reduces all columns on every rank).
    ``stuck_rec``: None, or a host-visible ``int64 [STUCK_ROWS,
    mailbox.STUCK_WORDS]`` stuck-poll record buffer (``stuck.stuck_buffer``):
    a poll that gives up records what it waited for there before the trap.
    ``trace_buf``: None, or an ``int64 [GRID, trace.EVENTS, WAVES]`` buffer
    that receives each wave's stage timestamps (``trace.py``).
    ``tree_mask``: None for chained rows, or int64 ``[rows]`` ancestor-or-self
    bitmasks of a tree verify's rows (``attention.attn_stage``; ``seq_len``
    then holds each row's position plus one).
    ``expert_ops``: (w13, w13 scales, w2, w2 scales, then the 8 strides:
    w13's expert and row strides, its scales', then w2's and its scales').
    ``proj_in``: int32 ``[rows, qkvg.proj_words(world)]``, the q | k | v projection
    that the previous launch's qnext stored, read when ``PLAN`` has no qkvg
    stage. ``proj_out``, ``w_next``: where the qnext tasks store the next
    layer's projection, and its fused BF16 weight (with a qnext stage).
    Each stage's own docstring gives its tensors' layouts.
    """
    peers = mailbox.load_peers(bases, RANK, layer & 1, schedule.world(PLAN))
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(
        scratch, mailbox.launch_tag(step, layer), PLAN, table, peers, stuck_rec
    )
    icache.enable()
    (
        w_qkvg,
        a_in,
        seq_len,
        slot,
        page_table,
        k_cache,
        v_cache,
        cos_sin,
        w_o,
        h_in,
        alpha1,
        beta1,
        pre_gain,
    ) = attn_ops
    (
        router_w,
        router_bias,
        w_pool,
        pre_exp_gain,
        pen_gain,
        w_post,
        post_gain,
        alpha2,
        beta2,
        in_gain,
        h_next,
        a_out,
    ) = moe_ops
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

    PROJ: gl.constexpr = not schedule.has_stage(PLAN, "qkvg")
    if not PROJ:
        task, active = schedule.stage_task(PLAN, "qkvg")
        if active:
            icache.ahead()
            qkvg.qkvg_stage(mb, task, w_qkvg, a_in, HIDDEN, "qkvg")
    if schedule.has_stage(PLAN, "gatec"):
        # The previous launch's gnext ran the first half of each task.
        task, active = schedule.stage_task(PLAN, "gatec")
        if active:
            icache.ahead()
            qkvg.gate_cont_stage(mb, task, w_qkvg, a_in, HIDDEN, proj_in, "gatec")
    else:
        task, active = schedule.stage_task(PLAN, "gate")
        if active:
            icache.ahead()
            qkvg.gate_stage(mb, task, w_qkvg, a_in, HIDDEN, "gate")
    task, active = schedule.stage_task(PLAN, "head")
    if active:
        icache.ahead()
        attention.head_stage(
            mb,
            task,
            seq_len,
            slot,
            k_cache,
            v_cache,
            cos_sin,
            proj_in,
            ROPE,
            PROJ,
            "head",
        )
    # The plan fixes the split count (its attn tasks); WIN is 0 or WINDOW,
    # so a launcher that still passes a split count before WIN is refused.
    gl.static_assert(_win_ok(WIN), "WIN must be 0 or WINDOW")
    SPLITS: gl.constexpr = attention.plan_splits(PLAN)
    # Several requests' attention tasks may outnumber the CTAs: rounds.
    G: gl.constexpr = schedule.grid(PLAN)
    attn_task, attn_rounds = schedule.stage_rounds(PLAN, "attn")
    for i in range(attn_rounds):
        icache.ahead()
        attention.attn_stage(
            mb,
            attn_task + i * G,
            seq_len,
            page_table,
            table_stride,
            k_cache,
            v_cache,
            cos_sin,
            proj_in,
            ROPE,
            PROJ,
            SPLITS,
            WIN,
            "attn",
            tree_mask,
        )
    merge_task, merge_rounds = schedule.stage_rounds(PLAN, "merge")
    if schedule.stage_tasks(PLAN, "merge") > G:
        # Past 8 rows (32 tasks a row): a CTA's rounds go in pairs, each
        # loading both before merging either, which overlaps the second's
        # latency; an odd last round alone.
        for i in range(0, merge_rounds - 1, 2):
            icache.ahead()
            attention.merge_pair_stage(
                mb, merge_task + i * G, merge_task + (i + 1) * G, SPLITS, "merge"
            )
        if merge_rounds % 2 == 1:
            icache.ahead()
            attention.merge_stage(
                mb, merge_task + (merge_rounds - 1) * G, SPLITS, "merge"
            )
    else:
        for i in range(merge_rounds):
            icache.ahead()
            attention.merge_stage(mb, merge_task + i * G, SPLITS, "merge")
    task, active = schedule.stage_task(PLAN, "oproj")
    if active:
        icache.ahead()
        attn_tail.oproj_stage(mb, task, w_o, RANK, "oproj")
    # The router before the tail: see _tail_and_route.
    task, active = schedule.stage_task(PLAN, "router")
    if active:
        icache.ahead()
        moe_route.router_stage(
            mb, task, router_w, pre_gain, h_in, alpha1, beta1, RANK, "router"
        )
    p_task, p_active = schedule.stage_task(PLAN, "pool")
    p_desc, p_ring = moe_pool.pool_ring(w_pool, schedule.world(PLAN))
    if p_active:
        moe_pool.pool_prefetch(p_task, p_desc, p_ring)
    task, active = schedule.stage_task(PLAN, "tail1")
    if active:
        icache.ahead()
        attn_tail.tail_stages(mb, task, h_in, alpha1, beta1, pre_gain, RANK)
    task, active = schedule.stage_task(PLAN, "topk")
    if active:
        icache.ahead()
        moe_route.topk_stage(mb, task, router_bias, "topk")
    if p_active:
        icache.ahead()
        moe_pool.pool_stage(mb, p_task, p_desc, p_ring, "pool")
    task, active = schedule.stage_task(PLAN, "pred")
    if active:
        icache.ahead()
        moe_pool.pred_stage(mb, task, RANK, "pred")
    task, active = schedule.stage_task(PLAN, "slt")
    if active:
        icache.ahead()
        moe_experts.slot_table_stage(mb, "slt")
    task, active = schedule.stage_task(PLAN, "xq")
    if active:
        icache.ahead()
        moe_experts.xq_stage(mb, task, pre_exp_gain, "xq")
    task, active = schedule.stage_task(PLAN, "ex1")
    if active:
        icache.ahead()
        moe_experts.ex1_stage(mb, task, w13, s13, s13_we, s13_wn, s13_se, s13_sn, "ex1")
    task, active = schedule.stage_task(PLAN, "ex2")
    if active:
        icache.ahead()
        moe_experts.ex2_stage(mb, task, w2, s2, s2_we, s2_wn, s2_se, s2_sn, RANK, "ex2")
    layer_tail(
        mb,
        pen_gain,
        w_post,
        post_gain,
        alpha2,
        beta2,
        in_gain,
        a_out,
        h_next,
        proj_out,
        w_next,
        PLAN,
        RANK,
    )
    trace.flush(table, trace_buf)
    # Last in the code: the stages' prefetches stay inside it (icache).
    icache.pad()
