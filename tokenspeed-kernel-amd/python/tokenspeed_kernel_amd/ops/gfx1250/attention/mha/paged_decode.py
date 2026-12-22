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

"""Paged MHA decode for gfx1250: graph-safe split-K over runtime lengths.

One work-group owns up to 64 folded query rows ``(query position, head of
the KV group)`` of one request and KV head, 16 per wave, and one split of
the keys that request's rows can see. Its waves share each page's K and V
tiles in LDS, so a page is read once for all of a KV head's rows. The split count is a grid dimension and each
program sizes its key range from the request's own length, so one binary
serves every length, page-table width and split count, and a captured graph
stays correct as the lengths grow. The splits' partials merge by their
base-2 log-sum-exp: in the decode launch, by the last split of a work-group
to arrive, when the caller lends zeroed arrival counters; else in a second
launch.

Query position ``t`` of ``max_seqlen_q`` rows sees the request's first
``seq_len - (max_seqlen_q - 1 - t)`` keys, the last ``window_left + 1`` of
them under a sliding window: a decode row, or a speculative verify's chain.
"""

from __future__ import annotations

import math

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_stores
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton

cdna5 = gl.amd.cdna5
tdm = cdna5.tdm

# The last split of a work-group merges its rows in the decode launch only
# while at least 8 work-groups merge per split: each merging work-group reads
# every split's partial of its rows, so many splits over few work-groups
# outrun the separate merge launch's parallelism. MI455X, 32/4 heads, head
# dim 64, FP8 cache, gated, 8 verify rows a request (16 work-groups a
# request), separate -> fused: one request 5.04 -> 4.89 us at 2 splits but
# 5.42 -> 5.63 at 3; 4 requests 7.55 -> 7.33 at 7 splits, 8.85 -> 9.66 at
# 11; 16 requests 16.0 -> 9.1 at 4 splits (1500 keys).
_FUSED_MERGE_WORKGROUPS_PER_SPLIT = 8

# Rows of one WMMA tile: the folded query rows one wave owns.
_WAVE_M = 16
# Most waves of a work-group; more rows take further row blocks.
_MAX_WAVES = 4
# Pages a work-group keeps in LDS: the next NUM_STAGES - 1 pages' K and V
# load while the current page computes.
NUM_STAGES = 3
# Splits never exceed this many; the reduce loops over them at runtime.
MAX_KV_SPLITS = 512
# Work-groups a CU holds for the split grid, for one-wave and for wider
# work-groups, measured with the split floor below and the reduce shape on
# MI455X at Muse Spark TP4 shapes: more splits cost the reduce more partials
# than they gain.
_PROGRAMS_PER_CU = {1: 4, 2: 2, 4: 2}
# Full layers of four-wave work-groups fill each CU twice as deep, and split
# at most _FULL_LAYER_MAX_SPLITS ways. Their keys rarely end together: with
# ragged lengths the longest request's chain sets the time. MI455X, Muse
# Spark TP4, 8-row verify, against 2 per CU (us per layer): 64k/131k/262k/450k
# 101.9 -> 77.9, 110k/180k/250k/550k 121.2 -> 89.6, 142k + 701k 84.0 -> 64.0,
# 8 requests 64k..550k 219.4 -> 147.5, 16 requests up to 700k 512.5 -> 296.2;
# equal lengths within 3% (4 x 210k 62.5 -> 62.2, 16 x 131k 135.3 -> 131.2).
# A single request keeps 128 splits: 256 took 60.5 -> 70.1 us at 823k. The
# count rounds down to a power of two, the reduce's bucket: 3 requests of
# 142k-209k took 64.4 us at 86 splits, 47.2 at 64 (2 per CU: 56.8).
_FULL_LAYER_PROGRAMS_PER_CU = {1: 4, 2: 2, 4: 4}
_FULL_LAYER_MAX_SPLITS = 128
# Pages a batch streams per KV head below which one-wave work-groups, each
# reading its own copy of a page, beat wider ones that share it: short
# contexts are latency bound and gain from the extra work-groups, long ones
# from reading a page once. MI455X, Muse Spark TP4, 8-row verify: one wave
# 5.8 us at 2k keys and 8.0 us at 16k, four waves 21.4 us at 142k where one
# wave took 28.8 us.
_SHARED_PAGE_MIN_PAGES = 384
_LOG2E = 1.4426950408889634
# Most splits the reduce merges per step, and its waves.
_REDUCE_BLOCK_S = 128
_REDUCE_WARPS = 8
# Fewest splits the reduce merges per step: two of the layout's split rows
# a thread, four a wave. The reduce pads the splits to a power of two no
# smaller, so each split keeps its thread and its place in the sums it has at
# _REDUCE_BLOCK_S and only padding shrinks: the merge is bitwise the same. At
# one row a thread the compiler fuses the products into the cross-lane sums
# instead, 1 ULP off. At 4 splits the padded 128 cost 19 us of a 26 us
# sliding layer (32 requests, MI455X, Muse Spark TP4).
_REDUCE_MIN_BLOCK_S = 4 * _REDUCE_WARPS
# One split count for each reduce variant serving can compile: each block
# width (32, 64, 128), with the count a multiple of 16 or not, which Triton
# specializes integer arguments (the count and the split strides) on.
_REDUCE_WARM_SPLITS = (2, 16, 33, 64, 65, 128)
# Fewest pages a split streams: below it the reduce's partials cost more than
# the extra parallelism gains.
_MIN_PAGES_PER_SPLIT = 4


@gluon.constexpr_function
def _mma_layout(IS_FP8, WAVES):
    instr_shape = [16, 16, 64] if IS_FP8 else [16, 16, 32]
    # Waves stack along the rows, one 16-row tile each.
    warp_bases = [[1 << i, 0] for i in range(WAVES.bit_length() - 1)]
    return gl.amd.AMDWMMALayout(
        3, transposed=True, warp_bases=warp_bases, instr_shape=instr_shape
    )


@gluon.constexpr_function
def _operand_layout(index, IS_FP8, WAVES):
    return gl.DotOperandLayout(index, _mma_layout(IS_FP8, WAVES), 16 if IS_FP8 else 8)


@gluon.constexpr_function
def _k_smem_layout(HEAD_DIM, BLOCK_N, IS_FP8):
    return gl.PaddedSharedLayout.with_identity_for(
        [[HEAD_DIM, 16 if IS_FP8 else 8]], [BLOCK_N, HEAD_DIM], [1, 0]
    )


@gluon.constexpr_function
def _v_smem_layout(HEAD_DIM, BLOCK_N):
    return gl.PaddedSharedLayout.with_identity_for(
        [[HEAD_DIM, 16]], [BLOCK_N, HEAD_DIM], [1, 0]
    )


@gluon.jit
def _issue_page(
    k_ptr,
    v_ptr,
    page_table_ptr,
    page_row,
    page,
    last_page,
    kv_head,
    stride_kp,
    stride_kh,
    stride_kn,
    stride_vp,
    stride_vh,
    stride_vn,
    k_slot,
    v_slot,
    HEAD_DIM: gl.constexpr,
    BLOCK_N: gl.constexpr,
    K_SMEM: gl.constexpr,
    V_SMEM: gl.constexpr,
):
    """Start loading one logical page's K and V tiles of ``kv_head``.

    A page past ``last_page`` reloads ``last_page`` so that every iteration
    issues the same two loads and waits for the same count.
    """
    logical = gl.minimum(page, last_page)
    physical = gl.load(page_table_ptr + page_row + logical).to(gl.int64)
    k_desc = tdm.make_tensor_descriptor(
        base=k_ptr + physical * stride_kp + kv_head * stride_kh,
        shape=(BLOCK_N, HEAD_DIM),
        strides=(stride_kn, 1),
        block_shape=(BLOCK_N, HEAD_DIM),
        layout=K_SMEM,
    )
    tdm.async_load(k_desc, [0, 0], k_slot)
    v_desc = tdm.make_tensor_descriptor(
        base=v_ptr + physical * stride_vp + kv_head * stride_vh,
        shape=(BLOCK_N, HEAD_DIM),
        strides=(stride_vn, 1),
        block_shape=(BLOCK_N, HEAD_DIM),
        layout=V_SMEM,
    )
    tdm.async_load(v_desc, [0, 0], v_slot)


# Lengths and table widths reach these through strides and split counts; keep
# them out of the specialization key so a growing context never recompiles.
# A mixed batch's decode rows follow its extend rows, so their page table and
# lengths may start at any row: keep pointer alignment out of the key too.
@gluon.jit(
    do_not_specialize=[
        "stride_page_table",
        "stride_mid_ot",
        "stride_mid_oh",
        "stride_mid_lt",
        "stride_mid_lh",
        "gate_stride",
    ],
    do_not_specialize_on_alignment=["page_table_ptr", "cache_seqlens_ptr"],
)
def gluon_mha_decode_paged_gfx1250(
    q_ptr,
    k_ptr,
    v_ptr,
    page_table_ptr,
    cache_seqlens_ptr,
    mid_o_ptr,
    mid_lse_ptr,
    counter_ptr,
    out_ptr,
    gate_ptr,
    stride_qt,
    stride_qh,
    stride_kp,
    stride_kh,
    stride_kn,
    stride_vp,
    stride_vh,
    stride_vn,
    stride_page_table,
    stride_mid_ot,
    stride_mid_oh,
    stride_mid_os,
    stride_mid_lt,
    stride_mid_lh,
    stride_ot,
    stride_oh,
    gate_stride,
    sm_scale_log2,
    SEQLEN_Q: gl.constexpr,
    GROUP_SIZE: gl.constexpr,
    ROW_BLOCKS: gl.constexpr,
    WINDOW_LEFT: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_N: gl.constexpr,
    IS_FP8: gl.constexpr,
    WAVES: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    FUSED_MERGE: gl.constexpr,
    GATED: gl.constexpr,
    NUM_Q_HEADS: gl.constexpr,
    GATE_EPS: gl.constexpr,
):
    """Store one key split's normalized partial and base-2 LSE per folded row.

    Program ``(request, kv_head * ROW_BLOCKS + row_block, split)``. Rows that
    see no key of the split store a zero partial and ``-inf``.

    ``FUSED_MERGE``: each split then bumps its work-group's arrival counter,
    and the last to arrive merges every split's partial of its rows into
    ``out_ptr`` (gated as :func:`gluon_mha_decode_paged_reduce_gfx1250`
    gates) and rearms the counter.
    """
    BLOCK_M: gl.constexpr = 16 * WAVES
    MMA: gl.constexpr = _mma_layout(IS_FP8, WAVES)
    K_SMEM: gl.constexpr = _k_smem_layout(HEAD_DIM, BLOCK_N, IS_FP8)
    V_SMEM: gl.constexpr = _v_smem_layout(HEAD_DIM, BLOCK_N)
    Q_OP: gl.constexpr = _operand_layout(0, IS_FP8, WAVES)
    K_OP: gl.constexpr = _operand_layout(1, IS_FP8, WAVES)
    V_OP: gl.constexpr = _operand_layout(1, IS_FP8, WAVES)
    P_OP: gl.constexpr = _operand_layout(0, IS_FP8, WAVES)
    row_layout: gl.constexpr = gl.SliceLayout(1, MMA)
    col_layout: gl.constexpr = gl.SliceLayout(0, MMA)

    num_splits = gl.num_programs(2)
    if WINDOW_LEFT < 0:
        # Consecutive work-groups go to different XCDs, so a full layer takes
        # one request's splits from consecutive program ids: a long request
        # then streams on every XCD. In the grid's order, request r of a
        # batch of 8k requests would keep to XCD r % 8.
        program = gl.program_id(0) + gl.num_programs(0) * (
            gl.program_id(1) + gl.num_programs(1) * gl.program_id(2)
        )
        split = program % num_splits
        request = program // num_splits // gl.num_programs(1)
        block = program // num_splits % gl.num_programs(1)
    else:
        request = gl.program_id(0)
        block = gl.program_id(1)
        split = gl.program_id(2)
    kv_head = block // ROW_BLOCKS
    row_block = block % ROW_BLOCKS

    # Key bounds of the request and of each row.
    seq_len = gl.load(cache_seqlens_ptr + request)
    first_end = gl.maximum(seq_len - (SEQLEN_Q - 1), 0)
    if WINDOW_LEFT >= 0:
        kv_lo = gl.maximum(first_end - (WINDOW_LEFT + 1), 0)
        # Keys every row sees start where the last row's window does.
        shared_lo = gl.maximum(seq_len - (WINDOW_LEFT + 1), 0)
    else:
        kv_lo = 0
        shared_lo = 0
    page_lo = kv_lo // BLOCK_N
    num_pages = gl.cdiv(seq_len, BLOCK_N) - page_lo
    pages_per_split = gl.cdiv(num_pages, num_splits)
    page_begin = page_lo + split * pages_per_split
    page_end = gl.minimum(page_begin + pages_per_split, page_lo + num_pages)
    last_page = gl.maximum(page_lo + num_pages - 1, 0)

    rows = row_block * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_layout)
    row_ok = rows < SEQLEN_Q * GROUP_SIZE
    q_pos = rows // GROUP_SIZE
    head = kv_head * GROUP_SIZE + rows % GROUP_SIZE
    token = request.to(gl.int64) * SEQLEN_Q + q_pos
    row_end = gl.maximum(seq_len - (SEQLEN_Q - 1 - q_pos), 0)
    if WINDOW_LEFT >= 0:
        row_start = gl.maximum(row_end - (WINDOW_LEFT + 1), 0)
    else:
        row_start = gl.zeros([BLOCK_M], gl.int32, layout=row_layout)

    q_rows = gl.convert_layout(token, gl.SliceLayout(1, Q_OP))
    q_heads = gl.convert_layout(head, gl.SliceLayout(1, Q_OP))
    q_mask = gl.convert_layout(row_ok, gl.SliceLayout(1, Q_OP))
    q_cols = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, Q_OP))
    q = gl.load(
        q_ptr
        + q_rows[:, None] * stride_qt
        + q_heads[:, None] * stride_qh
        + q_cols[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )

    k_bufs = gl.allocate_shared_memory(
        k_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_N, HEAD_DIM], K_SMEM
    )
    v_bufs = gl.allocate_shared_memory(
        v_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_N, HEAD_DIM], V_SMEM
    )

    m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, layout=row_layout)
    l_i = gl.zeros([BLOCK_M], gl.float32, layout=row_layout)
    acc = gl.zeros([BLOCK_M, HEAD_DIM], gl.float32, layout=MMA)

    page_row = request.to(gl.int64) * stride_page_table
    if page_begin < page_end:
        for stage in gl.static_range(NUM_STAGES - 1):
            _issue_page(
                k_ptr, v_ptr, page_table_ptr, page_row, page_begin + stage,
                last_page, kv_head, stride_kp, stride_kh, stride_kn, stride_vp,
                stride_vh, stride_vn, k_bufs.index(stage), v_bufs.index(stage),
                HEAD_DIM, BLOCK_N, K_SMEM, V_SMEM,
            )  # fmt: skip
        for page in range(page_begin, page_end):
            slot = (page - page_begin) % NUM_STAGES
            # The slot read one page ago takes the page NUM_STAGES - 1 ahead.
            ahead = (slot + NUM_STAGES - 1) % NUM_STAGES
            _issue_page(
                k_ptr, v_ptr, page_table_ptr, page_row, page + NUM_STAGES - 1,
                last_page, kv_head, stride_kp, stride_kh, stride_kn, stride_vp,
                stride_vh, stride_vn, k_bufs.index(ahead), v_bufs.index(ahead),
                HEAD_DIM, BLOCK_N, K_SMEM, V_SMEM,
            )  # fmt: skip
            # The next NUM_STAGES - 1 pages' loads stay in flight.
            tdm.async_wait(2 * (NUM_STAGES - 1))
            k = k_bufs.index(slot).permute([1, 0]).load(layout=K_OP)
            qk = cdna5.wmma(q, k, gl.zeros([BLOCK_M, BLOCK_N], gl.float32, MMA))
            key_lo = page * BLOCK_N
            # Pages every row sees in full (all but the last ones of a long
            # context) skip the mask; rows past the block's end read zeros.
            if key_lo < shared_lo or key_lo + BLOCK_N > first_end:
                keys = key_lo + gl.arange(0, BLOCK_N, layout=col_layout)
                visible = (
                    row_ok[:, None]
                    & (keys[None, :] >= row_start[:, None])
                    & (keys[None, :] < row_end[:, None])
                )
                qk = gl.where(visible, qk, float("-inf"))
            # The scale is positive, so it commutes with the maximum.
            m_new = gl.maximum(m_i, gl.max(qk, 1) * sm_scale_log2)
            # A row that has seen no key yet keeps a -inf max; rescale from 0.
            m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = gl.exp2(m_i - m_safe)
            p = gl.exp2(qk * sm_scale_log2 - m_safe[:, None])
            l_i = l_i * alpha + gl.sum(p, 1)
            m_i = m_new
            acc = acc * alpha[:, None]
            v = v_bufs.index(slot).load(layout=V_OP)
            if IS_FP8:
                p_op = p.to(v_ptr.dtype.element_ty, fp_downcast_rounding="rtne")
            else:
                p_op = p.to(v_ptr.dtype.element_ty)
            acc = cdna5.wmma(gl.convert_layout(p_op, P_OP), v, acc)
        # Drain the clamped load past the split before the LDS is released.
        tdm.async_wait(0)

    has_keys = l_i > 0.0
    l_safe = gl.where(has_keys, l_i, 1.0)
    # One reciprocal a row: a per-element division sinks into each masked
    # store's branch (32 branches a wave).
    out = acc * (1.0 / l_safe)[:, None]
    lse = gl.where(has_keys, m_i + gl.log2(l_safe), float("-inf"))

    cols = gl.arange(0, HEAD_DIM, layout=col_layout)
    mid_rows = token * stride_mid_ot + head.to(gl.int64) * stride_mid_oh
    # The launcher's partials are contiguous with HEAD_DIM innermost, so each
    # row starts HEAD_DIM-aligned: with the strides unspecialized, saying so
    # keeps the stores vectorized (one masked branch per element otherwise).
    mid_rows = gl.multiple_of(mid_rows, HEAD_DIM)
    lse_rows = token * stride_mid_lt + head * stride_mid_lh
    # ".cg" stores and loads work at device scope, so the merging program
    # does not read another program's partial stale from a non-coherent
    # cache, whichever XCD wrote it.
    CACHE: gl.constexpr = ".cg" if FUSED_MERGE else ""
    gl.store(
        mid_o_ptr + mid_rows[:, None] + split * stride_mid_os + cols[None, :],
        out,
        mask=row_ok[:, None],
        cache_modifier=CACHE,
    )
    gl.store(mid_lse_ptr + lse_rows + split, lse, mask=row_ok, cache_modifier=CACHE)
    if FUSED_MERGE:
        # Every wave drains its own stores, and the barrier orders all of
        # them before the relaxed counter bump that announces the partial.
        wait_stores()
        gl.barrier()
        counter = request * gl.num_programs(1) + block
        old = gl.atomic_add(counter_ptr + counter, 1, sem="relaxed", scope="gpu")
        if old == num_splits - 1:
            # Every other split has arrived; rearm for the next launch.
            gl.store(counter_ptr + counter, 0)
            _merge_rows(
                mid_o_ptr, mid_lse_ptr, out_ptr, gate_ptr, request, kv_head,
                row_block, num_splits, stride_mid_ot, stride_mid_oh,
                stride_mid_os, stride_mid_lt, stride_mid_lh, stride_ot,
                stride_oh, gate_stride, SEQLEN_Q, GROUP_SIZE, BLOCK_M,
                HEAD_DIM, GATED, NUM_Q_HEADS, GATE_EPS,
            )  # fmt: skip


@gluon.jit
def _merge_rows(
    mid_o_ptr,
    mid_lse_ptr,
    out_ptr,
    gate_ptr,
    request,
    kv_head,
    row_block,
    num_splits,
    stride_mid_ot,
    stride_mid_oh,
    stride_mid_os,
    stride_mid_lt,
    stride_mid_lh,
    stride_ot,
    stride_oh,
    gate_stride,
    SEQLEN_Q: gl.constexpr,
    GROUP_SIZE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    GATED: gl.constexpr,
    NUM_Q_HEADS: gl.constexpr,
    GATE_EPS: gl.constexpr,
):
    """Merge a work-group's rows over every split, in split order, and store
    them; the gate as :func:`gluon_mha_decode_paged_reduce_gfx1250`'s.

    The rows are laid out as the gated store needs them from the start, so no
    tile changes layout: with a gate, the separate gated norm's lanes along a
    head (``_output_gate_layout``), so a head's sum of squares reduces in its
    order.
    """
    if GATED:
        layout: gl.constexpr = _output_gate_layout(
            NUM_Q_HEADS, HEAD_DIM, gl.num_warps()
        )
    else:
        layout: gl.constexpr = gl.BlockedLayout(
            [1, 4], [2, 16], [gl.num_warps(), 1], [1, 0]
        )
    row_layout: gl.constexpr = gl.SliceLayout(1, layout)
    cols = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, layout))
    rows = row_block * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_layout)
    row_ok = rows < SEQLEN_Q * GROUP_SIZE
    token = request.to(gl.int64) * SEQLEN_Q + rows // GROUP_SIZE
    head = kv_head * GROUP_SIZE + rows % GROUP_SIZE
    mid_rows = gl.multiple_of(
        token * stride_mid_ot + head.to(gl.int64) * stride_mid_oh, HEAD_DIM
    )
    lse_rows = token * stride_mid_lt + head * stride_mid_lh

    m = gl.full([BLOCK_M], float("-inf"), gl.float32, layout=row_layout)
    total = gl.zeros([BLOCK_M], gl.float32, layout=row_layout)
    acc = gl.zeros([BLOCK_M, HEAD_DIM], gl.float32, layout=layout)
    for s in range(num_splits):
        lse = gl.load(
            mid_lse_ptr + lse_rows + s,
            mask=row_ok,
            other=float("-inf"),
            cache_modifier=".cg",
        )
        part = gl.load(
            mid_o_ptr + mid_rows[:, None] + s * stride_mid_os + cols[None, :],
            mask=row_ok[:, None],
            other=0.0,
            cache_modifier=".cg",
        )
        m_new = gl.maximum(m, lse)
        m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
        scale = gl.exp2(m - m_safe)
        weight = gl.exp2(lse - m_safe)
        acc = acc * scale[:, None] + part * weight[:, None]
        total = total * scale + weight
        m = m_new
    has_keys = total > 0.0
    out = acc * (1.0 / gl.where(has_keys, total, 1.0))[:, None]
    out = gl.where(has_keys[:, None], out, 0.0)
    out_rows = token * stride_ot + head.to(gl.int64) * stride_oh
    if GATED:
        values = out.to(out_ptr.dtype.element_ty).to(gl.float32)
        gate = gl.load(
            gate_ptr
            + token[:, None] * gate_stride
            + head[:, None] * HEAD_DIM
            + cols[None, :],
            mask=row_ok[:, None],
            other=0.0,
        ).to(gl.float32)
        variance = gl.sum(values * values, axis=1) / HEAD_DIM
        out = (
            values * gl.rsqrt(variance[:, None] + GATE_EPS) * (1 / (1 + gl.exp(-gate)))
        )
    gl.store(
        out_ptr + out_rows[:, None] + cols[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=row_ok[:, None],
    )


@gluon.constexpr_function
def _gate_values_per_lane(NUM_Q_HEADS, HEAD_DIM):
    """Values of a head each lane holds in the Triton
    ``weightless_rmsnorm_gated_sigmoid`` kernel, whose per-head sum of squares
    the gated store must reproduce.

    That kernel runs 4 waves of 32 lanes over one ``[next_power_of_2(heads),
    head_dim]`` BF16 tile per token, and Triton's default layout spreads the
    tile evenly over the lanes, at most one 16-byte vector (8 BF16 values) a
    lane: 4 values at 8 heads, 8 from 16 up (64-wide heads).
    """
    separate_op_lanes = 4 * 32  # its num_warps times the gfx1250 wave size
    vector_values = 8  # 16 bytes of BF16
    per_lane = triton.next_power_of_2(NUM_Q_HEADS) * HEAD_DIM // separate_op_lanes
    return max(1, min(per_lane, vector_values))


@gluon.constexpr_function
def _output_gate_layout(NUM_Q_HEADS, HEAD_DIM, NUM_WARPS):
    """The layout the gated store normalizes a head in: that of the separate
    op's tile (``_gate_values_per_lane`` values a lane, the rest of the head
    across lanes), so a head's sum of squares reduces in the same order. Each
    reduce program holds one head; the other lanes of a wave replicate it."""
    per_lane = _gate_values_per_lane(NUM_Q_HEADS, HEAD_DIM)
    head_lanes = HEAD_DIM // per_lane
    return gl.BlockedLayout(
        [1, per_lane], [32 // head_lanes, head_lanes], [NUM_WARPS, 1], [1, 0]
    )


@gluon.jit(
    do_not_specialize=[
        "num_splits",
        "stride_mid_ot",
        "stride_mid_oh",
        "stride_mid_lt",
        "stride_mid_lh",
        "gate_stride",
    ]
)
def gluon_mha_decode_paged_reduce_gfx1250(
    mid_o_ptr,
    mid_lse_ptr,
    out_ptr,
    gate_ptr,
    num_splits,
    stride_mid_ot,
    stride_mid_oh,
    stride_mid_os,
    stride_mid_lt,
    stride_mid_lh,
    stride_ot,
    stride_oh,
    gate_stride,
    HEAD_DIM: gl.constexpr,
    BLOCK_S: gl.constexpr,
    GATED: gl.constexpr,
    NUM_Q_HEADS: gl.constexpr,
    GATE_EPS: gl.constexpr,
):
    """Merge one (row, head)'s split partials by their base-2 LSE.

    One pass over ``BLOCK_S`` splits at a time, rescaling the running sum to
    each chunk's maximum. A row with no visible key writes 0.

    ``GATED`` stores ``rmsnorm(o) * sigmoid(gate)`` instead, with the BF16 gate
    row ``gate_ptr[row * gate_stride + head * HEAD_DIM]``: weightless RMSNorm
    over the head of the output rounded to the output dtype, then the sigmoid
    gate. Bitwise equal to storing the output and running
    ``weightless_rmsnorm_gated_sigmoid`` on its ``NUM_Q_HEADS`` heads with
    ``GATE_EPS``: same layout (``_output_gate_layout``), same arithmetic,
    ``tl.sigmoid`` written out.
    """
    token = gl.program_id(0).to(gl.int64)
    head = gl.program_id(1)
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 4], [2, 16], [gl.num_warps(), 1], [1, 0]
    )
    split_layout: gl.constexpr = gl.SliceLayout(1, layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, layout)
    lse_base = mid_lse_ptr + token * stride_mid_lt + head * stride_mid_lh
    o_base = mid_o_ptr + token * stride_mid_ot + head.to(gl.int64) * stride_mid_oh

    cols = gl.arange(0, HEAD_DIM, layout=col_layout)
    m = float("-inf")
    total = 0.0
    acc = gl.zeros([HEAD_DIM], gl.float32, layout=col_layout)
    for start in range(0, num_splits, BLOCK_S):
        splits = start + gl.arange(0, BLOCK_S, layout=split_layout)
        in_range = splits < num_splits
        lse = gl.load(lse_base + splits, mask=in_range, other=float("-inf"))
        part = gl.load(
            o_base + splits[:, None] * stride_mid_os + cols[None, :],
            mask=in_range[:, None],
            other=0.0,
        )
        m_new = gl.maximum(m, gl.max(lse, 0))
        m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
        scale = gl.exp2(m - m_safe)
        weight = gl.exp2(lse - m_safe)
        acc = acc * scale + gl.sum(part * weight[:, None], 0)
        total = total * scale + gl.sum(weight, 0)
        m = m_new
    out = gl.where(total > 0.0, acc / gl.where(total > 0.0, total, 1.0), 0.0)
    if GATED:
        gate_layout: gl.constexpr = _output_gate_layout(
            NUM_Q_HEADS, HEAD_DIM, gl.num_warps()
        )
        gate_cols = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, gate_layout))
        values = gl.convert_layout(
            out.to(out_ptr.dtype.element_ty), gl.SliceLayout(0, gate_layout)
        )
        values = gl.expand_dims(values, 0).to(gl.float32)
        gate = gl.load(gate_ptr + token * gate_stride + head * HEAD_DIM + gate_cols)
        gate = gl.expand_dims(gate, 0).to(gl.float32)
        variance = gl.sum(values * values, axis=1) / HEAD_DIM
        gated = (
            values * gl.rsqrt(variance[:, None] + GATE_EPS) * (1 / (1 + gl.exp(-gate)))
        )
        gl.store(
            out_ptr + token * stride_ot + head * stride_oh + gate_cols[None, :],
            gated.to(out_ptr.dtype.element_ty),
        )
    else:
        gl.store(
            out_ptr + token * stride_ot + head * stride_oh + cols,
            out.to(out_ptr.dtype.element_ty),
        )


def select_waves(folded_rows: int, batch_pages: int) -> int:
    """Waves of a work-group: one per 16 folded rows of a KV head, up to four,
    once the batch streams enough pages (``batch_pages``, summed over the
    requests' bound) that sharing each page pays for the fewer work-groups."""
    if batch_pages < _SHARED_PAGE_MIN_PAGES:
        return 1
    return min(_MAX_WAVES, triton.next_power_of_2(math.ceil(folded_rows / _WAVE_M)))


def select_kv_splits(
    num_requests: int,
    programs_per_split: int,
    max_pages: int,
    cu_count: int,
    waves: int,
    full_layer: bool,
) -> int:
    """Splits of the paged decode: enough work-groups of ``waves`` waves to
    fill the CUs, at least one page each. ``max_pages`` bounds the pages a
    request's rows see; ``full_layer`` says no key window bounds them."""
    if full_layer:
        target = _FULL_LAYER_PROGRAMS_PER_CU[waves] * cu_count
        most_splits = _FULL_LAYER_MAX_SPLITS if waves == _MAX_WAVES else MAX_KV_SPLITS
    else:
        target = _PROGRAMS_PER_CU[waves] * cu_count
        most_splits = MAX_KV_SPLITS
    splits = math.ceil(target / max(num_requests * programs_per_split, 1))
    if full_layer and waves == _MAX_WAVES:
        # The reduce compiles per power-of-two split bucket; fill it exactly.
        splits = 1 << (splits.bit_length() - 1)
    splits = min(splits, math.ceil(max_pages / _MIN_PAGES_PER_SPLIT))
    return max(1, min(splits, max_pages, most_splits))


def merges_in_decode(workgroups: int, num_splits: int) -> bool:
    """Whether the last split of each of ``workgroups`` work-groups merges its
    rows in the decode launch rather than a second launch merging them."""
    return workgroups >= _FUSED_MERGE_WORKGROUPS_PER_SPLIT * num_splits


def gluon_mha_decode_paged_num_counters_gfx1250(
    num_requests: int, max_seqlen_q: int, num_q_heads: int, num_kv_heads: int
) -> int:
    """Arrival counters a fused-merge decode launch of these shapes may use:
    one per work-group, at one wave each (the most row blocks)."""
    folded_rows = max_seqlen_q * (num_q_heads // num_kv_heads)
    return num_requests * num_kv_heads * math.ceil(folded_rows / _WAVE_M)


def _check_counters(
    counters: torch.Tensor, num_counters: int, device: torch.device
) -> None:
    if (
        counters.dtype != torch.int32
        or counters.device != device
        or not counters.is_contiguous()
        or counters.numel() < num_counters
    ):
        raise ValueError(
            f"the fused decode merge needs {num_counters} contiguous int32 "
            f"counters on {device}, got {counters.dtype} {tuple(counters.shape)} "
            f"on {counters.device}"
        )


def launch_gluon_mha_decode_paged_gfx1250(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_k: int,
    max_seqlen_q: int,
    window_left: int,
    softmax_scale: float | None,
    output_gate: torch.Tensor | None = None,
    output_gate_eps: float | None = None,
    *,
    counters: torch.Tensor | None,
) -> torch.Tensor:
    """Paged causal decode of ``max_seqlen_q`` rows per request.

    Args:
        q: ``[requests * max_seqlen_q, num_q_heads, head_dim]`` queries, each
            request's rows consecutive; BF16, FP16 or FP8 (E4M3 or E5M2, the
            cache's dtype, with unit scales).
        k_cache, v_cache: ``[pages, page_size, num_kv_heads, head_dim]``; page
            size 64; the inner stride must be 1.
        page_table: ``[requests, >= pages a request uses]`` int32 page ids.
        cache_seqlens: ``[requests]`` int32 keys a request has, its query
            rows included.
        max_seqlen_k: Upper bound of ``cache_seqlens``; it only sizes the
            split count, so it may change from call to call without a
            recompile.
        max_seqlen_q: Query rows per request.
        window_left: Exclusive left sliding window, or -1 for full attention.
        softmax_scale: Logit scale; ``head_dim ** -0.5`` when None.
        output_gate: Optional BF16 gate logits ``[rows, num_q_heads *
            head_dim]`` with a unit inner stride; the output is then
            ``weightless_rmsnorm_gated_sigmoid(output, output_gate)`` with the
            same bits, computed in the merge's store.
        output_gate_eps: The gated RMSNorm's epsilon; given exactly with
            ``output_gate``.
        counters: Zeroed int32 arrival counters, at least
            :func:`gluon_mha_decode_paged_num_counters_gfx1250` of them. With
            few splits per work-group, the last split of each work-group
            merges its rows in the decode launch and leaves the counters
            zeroed, so launches ordered on one stream may share them.
            ``None`` always merges in a second launch.

    Returns:
        ``[requests * max_seqlen_q, num_q_heads, head_dim]`` output, BF16 for
        FP8 inputs, else the input dtype.
    """
    total_rows, num_q_heads, head_dim = q.shape
    num_pages, page_size, num_kv_heads, cache_head_dim = k_cache.shape
    num_requests = cache_seqlens.shape[0]
    if v_cache.shape != k_cache.shape:
        raise ValueError("K and V caches must have the same shape")
    if page_size != 64 or head_dim not in (64, 128) or cache_head_dim != head_dim:
        raise ValueError(
            f"paged decode takes page size 64 and head dim 64 or 128, got "
            f"page size {page_size}, head dims {head_dim} and {cache_head_dim}"
        )
    if num_q_heads % num_kv_heads:
        raise ValueError("num_q_heads must be a multiple of num_kv_heads")
    if total_rows != num_requests * max_seqlen_q:
        raise ValueError(
            f"q has {total_rows} rows, expected {num_requests} requests x "
            f"{max_seqlen_q} rows"
        )
    if q.dtype != k_cache.dtype or v_cache.dtype != k_cache.dtype:
        raise TypeError("q, K and V must share a dtype")
    if q.stride(2) != 1 or k_cache.stride(3) != 1 or v_cache.stride(3) != 1:
        raise ValueError("q, K and V must have a unit inner stride")
    if page_table.dtype != torch.int32 or cache_seqlens.dtype != torch.int32:
        raise TypeError("page_table and cache_seqlens must be int32")
    if page_table.stride(1) != 1:
        raise ValueError("page_table rows must be contiguous")
    if (output_gate is None) != (output_gate_eps is None):
        raise ValueError("output_gate and output_gate_eps come together")
    if output_gate is not None and (
        output_gate.shape != (total_rows, num_q_heads * head_dim)
        or output_gate.dtype != torch.bfloat16
        or output_gate.stride(1) != 1
        or q.dtype == torch.float16
    ):
        raise ValueError(
            f"output_gate must be BF16 [{total_rows}, {num_q_heads * head_dim}] "
            f"with a unit inner stride, for a BF16 output"
        )

    is_fp8 = q.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    out_dtype = torch.bfloat16 if is_fp8 else q.dtype
    output = torch.empty(q.shape, dtype=out_dtype, device=q.device)
    if total_rows == 0:
        return output
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5

    group_size = num_q_heads // num_kv_heads
    folded_rows = max_seqlen_q * group_size
    seen = max_seqlen_k if window_left < 0 else window_left + max_seqlen_q
    max_pages = math.ceil(min(seen, max_seqlen_k) / page_size) + 1
    waves = select_waves(folded_rows, num_requests * max_pages)
    row_blocks = math.ceil(folded_rows / (_WAVE_M * waves))
    cu_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    num_splits = select_kv_splits(
        num_requests,
        num_kv_heads * row_blocks,
        max_pages,
        cu_count,
        waves,
        full_layer=window_left < 0,
    )

    mid_o = torch.empty(
        (total_rows, num_q_heads, num_splits, head_dim),
        dtype=torch.float32,
        device=q.device,
    )
    mid_lse = torch.empty(
        (total_rows, num_q_heads, num_splits), dtype=torch.float32, device=q.device
    )
    workgroups = num_requests * num_kv_heads * row_blocks
    if counters is not None:
        _check_counters(counters, workgroups, q.device)
    fused = counters is not None and merges_in_decode(workgroups, num_splits)
    gated = output_gate is not None
    gluon_mha_decode_paged_gfx1250[
        (num_requests, num_kv_heads * row_blocks, num_splits)
    ](
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        mid_o,
        mid_lse,
        counters if fused else mid_lse,
        output,
        output_gate if gated else output,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(2),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(2),
        v_cache.stride(1),
        page_table.stride(0),
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        output.stride(0),
        output.stride(1),
        output_gate.stride(0) if gated else 0,
        softmax_scale * _LOG2E,
        SEQLEN_Q=max_seqlen_q,
        GROUP_SIZE=group_size,
        ROW_BLOCKS=row_blocks,
        WINDOW_LEFT=window_left,
        HEAD_DIM=head_dim,
        BLOCK_N=page_size,
        IS_FP8=is_fp8,
        WAVES=waves,
        NUM_STAGES=NUM_STAGES,
        FUSED_MERGE=fused,
        GATED=fused and gated,
        NUM_Q_HEADS=num_q_heads if fused and gated else 0,
        GATE_EPS=output_gate_eps if fused and gated else 0.0,
        num_warps=waves,
        # The fused merge's store drain is an extern call.
        **(extern_compile_options() if fused else {}),
    )
    if fused:
        return output
    run_gluon_mha_decode_paged_reduce_gfx1250(
        mid_o,
        mid_lse,
        output,
        output_gate,
        output_gate_eps,
        launch=lambda kernel, grid, *args, **kwargs: kernel[grid](*args, **kwargs),
    )
    return output


def reduce_block_s(num_splits: int) -> int:
    """Splits the reduce merges per step for ``num_splits`` partials."""
    return min(
        _REDUCE_BLOCK_S,
        max(_REDUCE_MIN_BLOCK_S, triton.next_power_of_2(num_splits)),
    )


def run_gluon_mha_decode_paged_reduce_gfx1250(
    mid_o: torch.Tensor,
    mid_lse: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    output_gate_eps: float | None,
    *,
    launch,
) -> None:
    """Launch, through ``launch``, the merge of ``mid_o``'s split partials
    into ``output``, gated by ``output_gate`` unless it is None.

    Args:
        mid_o: FP32 partials, (rows, heads, splits, head_dim).
        mid_lse: FP32 base-2 LSE of the partials, (rows, heads, splits).
        output: The merged rows, (rows, heads, head_dim).
        output_gate: BF16 gate rows, or None for no output gate.
        output_gate_eps: The gate's RMSNorm epsilon; unread without a gate.
        launch: Called as ``launch(kernel, grid, *args, **kwargs)``.
    """
    total_rows, num_q_heads, num_splits, head_dim = mid_o.shape
    gated = output_gate is not None
    launch(
        gluon_mha_decode_paged_reduce_gfx1250,
        (total_rows, num_q_heads),
        mid_o,
        mid_lse,
        output,
        output_gate if gated else output,
        num_splits,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        output.stride(0),
        output.stride(1),
        output_gate.stride(0) if gated else 0,
        HEAD_DIM=head_dim,
        BLOCK_S=reduce_block_s(num_splits),
        GATED=gated,
        NUM_Q_HEADS=num_q_heads if gated else 0,
        GATE_EPS=output_gate_eps if gated else 0.0,
        num_warps=_REDUCE_WARPS,
    )


def warm_gluon_mha_decode_paged_reduce_gfx1250(
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    output_gate_eps: float | None,
) -> None:
    """Compile, without launching, the reduce into ``output`` (gated as
    :func:`run_gluon_mha_decode_paged_reduce_gfx1250`) for every split count,
    so no batch compiles one later."""
    _, num_q_heads, head_dim = output.shape
    for num_splits in _REDUCE_WARM_SPLITS:
        # One row: the row count reaches no stride the kernel specializes on.
        mid_o = torch.empty(
            (1, num_q_heads, num_splits, head_dim),
            dtype=torch.float32,
            device=output.device,
        )
        mid_lse = torch.empty(
            (1, num_q_heads, num_splits), dtype=torch.float32, device=output.device
        )
        run_gluon_mha_decode_paged_reduce_gfx1250(
            mid_o,
            mid_lse,
            output,
            output_gate,
            output_gate_eps,
            launch=lambda kernel, grid, *args, **kwargs: compile_ahead(
                kernel, *args, **kwargs
            ),
        )
