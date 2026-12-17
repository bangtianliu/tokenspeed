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
"""Paged causal MHA extend for gfx1250: new query rows over a paged prefix.

The extend rows of a request are the last ``q_len`` positions of its
``seq_len`` keys, so row ``t`` sees keys up to ``seq_len - q_len + t``, the
last ``window_left + 1`` of them under a sliding window. Rows fold as in the
paged decode, ``(query position, head of the KV group)``, into 16-row WMMA
tiles; a wave holds one or two tiles, and a work-group's waves share each
TDM-loaded page in LDS. Pages every row of a
block sees in full skip the mask; only the block's diagonal and window edge
pages pay for it. A grid too small for the CUs splits the keys, and the
decode's reduce merges the partials; otherwise each work-group writes its
output directly.
"""

from __future__ import annotations

import math

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.paged_decode import (
    _LOG2E,
    MAX_KV_SPLITS,
    _issue_page,
    _k_smem_layout,
    _mma_layout,
    _operand_layout,
    _v_smem_layout,
    run_gluon_mha_decode_paged_reduce_gfx1250,
    warm_gluon_mha_decode_paged_reduce_gfx1250,
)

cdna5 = gl.amd.cdna5
tdm = cdna5.tdm

# 16-row WMMA tiles of a work-group (64 folded rows), and pages it keeps in
# LDS.
ROW_TILES = 4
NUM_STAGES = 3
# Every work-group streams the whole visible prefix of its KV head, so once
# the prefix outgrows the caches, KV traffic scales with the work-groups.
# Sixteen tiles (256 folded rows) read it a quarter as often. MI455X, FP8,
# 8192 rows, 32 query and 4 KV heads, head dim 64, one tile a wave: 4 and 16
# tiles tie at 393k keys (~192 MiB of K and V), 16 win from 524k
# (20.1 -> 18.5 ms) and at 1M keys 59 -> 37 ms; at 131k keys 16 lose 2%.
WIDE_ROW_TILES = 16
_WIDE_MIN_KV_BYTES = 192 << 20
# Tiles a wave holds, by the work-group's tiles. Each wave reads every page's
# K and V from LDS into its operand registers, so two tiles a wave read LDS
# half as often per row; the work-group keeps its rows, so the result and
# the key splits are unchanged. MI455X, 32 query and 4 KV heads, 512-8192
# rows over 8k-400k keys: the wide work-group as 8 waves of two tiles beats
# 16 of one in every case, FP8 head dim 64 by 1-13% (8192 rows over 400k
# keys 14283 -> 12370 us), BF16 head dim 64 by 24-36% and 128 by 8-21%. The
# narrow one as 2 waves of two tiles is mixed (-10% to +22%), so it keeps one.
# A narrow batch whose rows fill at least four 128-row work-groups a CU
# runs those, four waves of two tiles each, instead of 64-row ones. It is
# taken only where neither size splits the keys, so each row streams its
# pages in one work-group either way and gets the same bits. MI455X, 32
# query and 4 KV heads, 4096-16384 rows over 0-32k cached keys: FP8 head
# dim 64 under a 2047-key window 10-22% faster (8192 rows 90 -> 75 us),
# BF16 head dim 128 6-19%, full attention FP8 8-23% past a fresh prompt.
# At exactly four a CU (4096 rows) a fresh FP8 full prompt loses 9% and
# BF16 head dim 64 under a 511-key window up to 14%; at two a CU it is
# mixed and at one it loses, so smaller batches keep 64 rows.
MEDIUM_ROW_TILES = 8
_MEDIUM_MIN_PROGRAMS_PER_CU = 4
_WAVE_ROW_TILES = {ROW_TILES: 1, MEDIUM_ROW_TILES: 2, WIDE_ROW_TILES: 2}
# Work-groups a CU holds before the keys split.
_PROGRAMS_PER_CU = 2
# Fewest pages a split streams.
_MIN_PAGES_PER_SPLIT = 8
# A split's price and gain, MI455X, 8-row verify at Muse Spark TP4 shapes:
# a work-group spends about _PAGE_US on each page of its chain (unsplit,
# one request: 13.8 us at 34 pages, 16.5 at 48, 137 at 513), and the reduce
# launch _MERGE_US plus _MERGE_US_PER_ROW per (row, head) it merges (3.7 us
# at 256, 9.1 at 8192). Sliding layers at 32 requests: 19.7 us split four
# ways, 15.0 unsplit.
_PAGE_US = 0.2
_MERGE_US = 3.5
_MERGE_US_PER_ROW = 0.68e-3


@gluon.jit(
    do_not_specialize=[
        "row_blocks",
        "stride_page_table",
        "stride_mid_ot",
        "stride_mid_oh",
        "stride_mid_lt",
        "stride_mid_lh",
    ]
)
def gluon_mha_extend_paged_gfx1250(
    q_ptr,
    k_ptr,
    v_ptr,
    page_table_ptr,
    cache_seqlens_ptr,
    cu_seqlens_q_ptr,
    out_ptr,
    mid_o_ptr,
    mid_lse_ptr,
    row_blocks,
    stride_qt,
    stride_qh,
    stride_kp,
    stride_kh,
    stride_kn,
    stride_vp,
    stride_vh,
    stride_vn,
    stride_page_table,
    stride_ot,
    stride_oh,
    stride_mid_ot,
    stride_mid_oh,
    stride_mid_os,
    stride_mid_lt,
    stride_mid_lh,
    sm_scale_log2,
    GROUP_SIZE: gl.constexpr,
    WINDOW_LEFT: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_N: gl.constexpr,
    IS_FP8: gl.constexpr,
    WAVES: gl.constexpr,
    WAVE_ROW_TILES: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    SPLIT: gl.constexpr,
):
    """One block of folded rows of one request and KV head, over one split
    of the keys they see.

    Grid ``(requests, kv_heads * row_blocks, splits)``; each work-group
    takes ``(request, kv_head * row_blocks + row_block, split)`` from its
    linear id, the block fastest. Without
    ``SPLIT`` it stores the normalized output; with it, the partial and
    base-2 LSE per row, ``-inf`` where a row sees no key of the split.
    """
    # Waves stack along the rows; with two tiles a wave, wave ``w`` holds
    # rows ``16 w`` and ``16 (w + WAVES)`` onward, one K and V operand load
    # serving both.
    BLOCK_M: gl.constexpr = 16 * WAVE_ROW_TILES * WAVES
    MMA: gl.constexpr = _mma_layout(IS_FP8, WAVES)
    K_SMEM: gl.constexpr = _k_smem_layout(HEAD_DIM, BLOCK_N, IS_FP8)
    V_SMEM: gl.constexpr = _v_smem_layout(HEAD_DIM, BLOCK_N)
    Q_OP: gl.constexpr = _operand_layout(0, IS_FP8, WAVES)
    K_OP: gl.constexpr = _operand_layout(1, IS_FP8, WAVES)
    V_OP: gl.constexpr = _operand_layout(1, IS_FP8, WAVES)
    P_OP: gl.constexpr = _operand_layout(0, IS_FP8, WAVES)
    row_layout: gl.constexpr = gl.SliceLayout(1, MMA)
    col_layout: gl.constexpr = gl.SliceLayout(0, MMA)

    # Work-groups go to the XCDs round-robin by linear program id, so the
    # row blocks, not the requests, are the fastest: with requests fastest,
    # a batch of 2 or 4 requests put each request's blocks on 4 or 2 of the
    # 8 XCDs, and a Mix step's chunk shares its sliding-layer launch with
    # the verify requests' few rows (8192 rows over a 2047-key window beside
    # 3 verify requests, MI455X FP8: 305 -> 106 us; 2048 rows 81 -> 39 us).
    num_requests = gl.num_programs(0)
    num_blocks = gl.num_programs(1)
    num_splits = gl.num_programs(2)
    program = gl.program_id(0) + num_requests * (
        gl.program_id(1) + num_blocks * gl.program_id(2)
    )
    block = program % num_blocks
    request = program // num_blocks % num_requests
    split = program // (num_blocks * num_requests)
    kv_head = block // row_blocks
    row_block = block % row_blocks

    q_begin = gl.load(cu_seqlens_q_ptr + request)
    q_len = gl.load(cu_seqlens_q_ptr + request + 1) - q_begin
    first_row = row_block * BLOCK_M
    # Row blocks past this request's rows have nothing to do.
    if first_row < q_len * GROUP_SIZE:
        seq_len = gl.load(cache_seqlens_ptr + request)
        q_start = seq_len - q_len
        first_pos = first_row // GROUP_SIZE
        last_pos = gl.minimum((first_row + BLOCK_M - 1) // GROUP_SIZE, q_len - 1)
        # Keys every row of the block sees: [shared_lo, shared_hi).
        shared_hi = q_start + first_pos + 1
        block_hi = q_start + last_pos + 1
        if WINDOW_LEFT >= 0:
            block_lo = gl.maximum(shared_hi - (WINDOW_LEFT + 1), 0)
            shared_lo = gl.maximum(block_hi - (WINDOW_LEFT + 1), 0)
        else:
            block_lo = 0
            shared_lo = 0
        page_lo = block_lo // BLOCK_N
        num_pages = gl.cdiv(block_hi, BLOCK_N) - page_lo
        pages_per_split = gl.cdiv(num_pages, num_splits)
        page_begin = page_lo + split * pages_per_split
        page_end = gl.minimum(page_begin + pages_per_split, page_lo + num_pages)
        last_page = gl.maximum(page_lo + num_pages - 1, 0)

        rows = first_row + gl.arange(0, BLOCK_M, layout=row_layout)
        row_ok = rows < q_len * GROUP_SIZE
        q_pos = rows // GROUP_SIZE
        head = kv_head * GROUP_SIZE + rows % GROUP_SIZE
        token = q_begin.to(gl.int64) + q_pos
        row_end = q_start + q_pos + 1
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
                    last_page, kv_head, stride_kp, stride_kh, stride_kn,
                    stride_vp, stride_vh, stride_vn, k_bufs.index(stage),
                    v_bufs.index(stage), HEAD_DIM, BLOCK_N, K_SMEM, V_SMEM,
                )  # fmt: skip
            for page in range(page_begin, page_end):
                slot = (page - page_begin) % NUM_STAGES
                ahead = (slot + NUM_STAGES - 1) % NUM_STAGES
                _issue_page(
                    k_ptr, v_ptr, page_table_ptr, page_row,
                    page + NUM_STAGES - 1, last_page, kv_head, stride_kp,
                    stride_kh, stride_kn, stride_vp, stride_vh, stride_vn,
                    k_bufs.index(ahead), v_bufs.index(ahead),
                    HEAD_DIM, BLOCK_N, K_SMEM, V_SMEM,
                )  # fmt: skip
                tdm.async_wait(2 * (NUM_STAGES - 1))
                k = k_bufs.index(slot).permute([1, 0]).load(layout=K_OP)
                qk = cdna5.wmma(q, k, gl.zeros([BLOCK_M, BLOCK_N], gl.float32, MMA))
                key_lo = page * BLOCK_N
                if key_lo < shared_lo or key_lo + BLOCK_N > shared_hi:
                    # A diagonal or window-edge page: mask per row.
                    keys = key_lo + gl.arange(0, BLOCK_N, layout=col_layout)
                    visible = (
                        row_ok[:, None]
                        & (keys[None, :] >= row_start[:, None])
                        & (keys[None, :] < row_end[:, None])
                    )
                    qk = gl.where(visible, qk, float("-inf"))
                # The scale is positive, so it commutes with the maximum.
                m_new = gl.maximum(m_i, gl.max(qk, 1) * sm_scale_log2)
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
            tdm.async_wait(0)

        has_keys = l_i > 0.0
        l_safe = gl.where(has_keys, l_i, 1.0)
        out = acc / l_safe[:, None]
        cols = gl.arange(0, HEAD_DIM, layout=col_layout)
        if SPLIT:
            lse = gl.where(has_keys, m_i + gl.log2(l_safe), float("-inf"))
            mid_rows = token * stride_mid_ot + head.to(gl.int64) * stride_mid_oh
            gl.store(
                mid_o_ptr + mid_rows[:, None] + split * stride_mid_os + cols[None, :],
                out,
                mask=row_ok[:, None],
            )
            gl.store(
                mid_lse_ptr + token * stride_mid_lt + head * stride_mid_lh + split,
                lse,
                mask=row_ok,
            )
        else:
            out_rows = token * stride_ot + head.to(gl.int64) * stride_oh
            gl.store(
                out_ptr + out_rows[:, None] + cols[None, :],
                out.to(out_ptr.dtype.element_ty),
                mask=row_ok[:, None],
            )


def select_extend_splits(
    programs: int, max_pages: int, cu_count: int, merged_rows: int
) -> int:
    """Key splits of the extend: one while ``programs`` work-groups fill the
    CUs, else enough to, at least ``_MIN_PAGES_PER_SPLIT`` pages each. A split
    must save its work-groups more time than the merge of ``merged_rows``
    (query row, head) pairs costs, else one: short prefixes in large batches
    stream their pages faster than the reduce merges them."""
    target = _PROGRAMS_PER_CU * cu_count
    if programs >= target:
        return 1
    splits = math.ceil(target / max(programs, 1))
    splits = min(splits, math.ceil(max_pages / _MIN_PAGES_PER_SPLIT))
    splits = max(1, min(splits, MAX_KV_SPLITS))
    saved_us = _PAGE_US * (max_pages - math.ceil(max_pages / splits))
    merge_us = _MERGE_US + _MERGE_US_PER_ROW * merged_rows
    return splits if saved_us > merge_us else 1


def launch_gluon_mha_extend_paged_gfx1250(
    q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    window_left: int,
    softmax_scale: float | None,
) -> torch.Tensor:
    """Paged causal extend: each request's new rows over its cached keys.

    Args:
        q: ``[total_q, num_q_heads, head_dim]`` new rows, a request's
            consecutive; BF16, FP16 or FP8 (E4M3 or E5M2, the cache's dtype,
            with unit scales).
        cu_seqlens_q: ``[requests + 1]`` int32 row offsets of the requests.
        k_cache, v_cache: ``[pages, 64, num_kv_heads, head_dim]``, the new
            rows' keys included; head dim 64 or 128; unit inner stride.
        page_table: ``[requests, >= pages a request uses]`` int32 page ids.
        cache_seqlens: ``[requests]`` int32 keys of each request, its new
            rows included.
        max_seqlen_q: Upper bound of a request's new rows; sizes the grid.
        max_seqlen_k: Upper bound of ``cache_seqlens``; sizes the split.
        window_left: Exclusive left sliding window, or -1 for full attention.
        softmax_scale: Logit scale; ``head_dim ** -0.5`` when None.

    Returns:
        ``[total_q, num_q_heads, head_dim]``, BF16 for FP8 inputs, else the
        input dtype.
    """
    total_q, num_q_heads, head_dim = q.shape
    num_pages, page_size, num_kv_heads, cache_head_dim = k_cache.shape
    num_requests = cache_seqlens.shape[0]
    if v_cache.shape != k_cache.shape:
        raise ValueError("K and V caches must have the same shape")
    if page_size != 64 or head_dim not in (64, 128) or cache_head_dim != head_dim:
        raise ValueError(
            f"paged extend takes page size 64 and head dim 64 or 128, got "
            f"page size {page_size}, head dims {head_dim} and {cache_head_dim}"
        )
    if num_q_heads % num_kv_heads:
        raise ValueError("num_q_heads must be a multiple of num_kv_heads")
    if cu_seqlens_q.shape[0] != num_requests + 1:
        raise ValueError("cu_seqlens_q must hold requests + 1 offsets")
    if q.dtype != k_cache.dtype or v_cache.dtype != k_cache.dtype:
        raise TypeError("q, K and V must share a dtype")
    if q.stride(2) != 1 or k_cache.stride(3) != 1 or v_cache.stride(3) != 1:
        raise ValueError("q, K and V must have a unit inner stride")
    if (
        page_table.dtype != torch.int32
        or cache_seqlens.dtype != torch.int32
        or cu_seqlens_q.dtype != torch.int32
    ):
        raise TypeError("page_table, cache_seqlens and cu_seqlens_q must be int32")
    if page_table.stride(1) != 1:
        raise ValueError("page_table rows must be contiguous")

    if total_q == 0 or max_seqlen_q == 0:
        is_fp8 = q.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        return torch.empty(
            q.shape, dtype=torch.bfloat16 if is_fp8 else q.dtype, device=q.device
        )

    group_size = num_q_heads // num_kv_heads
    seen = max_seqlen_k if window_left < 0 else window_left + max_seqlen_q
    max_pages = math.ceil(min(seen, max_seqlen_k) / page_size) + 1
    # Bytes of K and V a request's rows see, over all its KV heads. Two
    # values at most, so serving compiles at most two wide/narrow variants.
    seen_kv_bytes = (
        2 * min(seen, max_seqlen_k) * num_kv_heads * head_dim * k_cache.element_size()
    )
    row_tiles = (
        WIDE_ROW_TILES
        if seen_kv_bytes >= _WIDE_MIN_KV_BYTES
        and max_seqlen_q * group_size >= 16 * WIDE_ROW_TILES
        else ROW_TILES
    )
    row_blocks = math.ceil(max_seqlen_q * group_size / (16 * row_tiles))
    cu_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    programs = num_requests * num_kv_heads * row_blocks
    merged_rows = total_q * num_q_heads
    num_splits = select_extend_splits(programs, max_pages, cu_count, merged_rows)
    if row_tiles == ROW_TILES and num_splits == 1:
        medium_blocks = math.ceil(max_seqlen_q * group_size / (16 * MEDIUM_ROW_TILES))
        # Work-groups that hold rows, counted over the batch's rows.
        busy = num_kv_heads * math.ceil(total_q * group_size / (16 * MEDIUM_ROW_TILES))
        medium_programs = num_requests * num_kv_heads * medium_blocks
        if (
            busy >= _MEDIUM_MIN_PROGRAMS_PER_CU * cu_count
            and select_extend_splits(medium_programs, max_pages, cu_count, merged_rows)
            == 1
        ):
            row_tiles = MEDIUM_ROW_TILES
    return _run_extend(
        q,
        cu_seqlens_q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        max_seqlen_q,
        window_left,
        softmax_scale,
        row_tiles=row_tiles,
        wave_row_tiles=_WAVE_ROW_TILES[row_tiles],
        num_splits=num_splits,
        launch=lambda kernel, grid, *args, **kwargs: kernel[grid](*args, **kwargs),
    )


def warm_gluon_mha_extend_paged_gfx1250(
    q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_q: int,
    window_left: int,
    softmax_scale: float | None,
) -> None:
    """Compile, without launching, the extend of every batch shape.

    The work-group's rows and whether the keys split follow the batch's rows and
    cached keys (``launch_gluon_mha_extend_paged_gfx1250``). Startup warmup
    calls this beside one extend with the arguments of that launcher, so a
    later batch of the same heads, dtype and window compiles nothing,
    however long its cached prefix.
    """
    if q.shape[0] == 0 or max_seqlen_q == 0:
        return
    # The medium work-group never splits.
    for row_tiles, num_splits in (
        (ROW_TILES, 1), (ROW_TILES, 2), (MEDIUM_ROW_TILES, 1),
        (WIDE_ROW_TILES, 1), (WIDE_ROW_TILES, 2),
    ):  # fmt: skip
        _run_extend(
            q,
            cu_seqlens_q,
            k_cache,
            v_cache,
            page_table,
            cache_seqlens,
            max_seqlen_q,
            window_left,
            softmax_scale,
            row_tiles=row_tiles,
            wave_row_tiles=_WAVE_ROW_TILES[row_tiles],
            num_splits=num_splits,
            launch=lambda kernel, grid, *args, **kwargs: compile_ahead(
                kernel, *args, **kwargs
            ),
        )

    is_fp8 = q.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    output = torch.empty(
        q.shape, dtype=torch.bfloat16 if is_fp8 else q.dtype, device=q.device
    )
    warm_gluon_mha_decode_paged_reduce_gfx1250(output, None, None)


def _run_extend(
    q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_q: int,
    window_left: int,
    softmax_scale: float | None,
    *,
    row_tiles: int,
    wave_row_tiles: int,
    num_splits: int,
    launch,
) -> torch.Tensor:
    """Launch, through ``launch``, the extend with ``num_splits`` and
    ``row_tiles`` 16-row tiles a work-group, ``wave_row_tiles`` of them a
    wave."""
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads, page_size = k_cache.shape[2], k_cache.shape[1]
    num_requests = cache_seqlens.shape[0]
    group_size = num_q_heads // num_kv_heads
    row_blocks = math.ceil(max_seqlen_q * group_size / (16 * row_tiles))
    waves = row_tiles // wave_row_tiles
    is_fp8 = q.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    out_dtype = torch.bfloat16 if is_fp8 else q.dtype
    output = torch.empty(q.shape, dtype=out_dtype, device=q.device)
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5
    split = num_splits > 1
    if split:
        mid_o = torch.empty(
            (total_q, num_q_heads, num_splits, head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        mid_lse = torch.empty(
            (total_q, num_q_heads, num_splits), dtype=torch.float32, device=q.device
        )
    else:
        # Unread without a split; any FP32 tensors keep the signature.
        mid_o = mid_lse = torch.empty(
            (1, 1, 1, 1), dtype=torch.float32, device=q.device
        )
    launch(
        gluon_mha_extend_paged_gfx1250,
        (num_requests, num_kv_heads * row_blocks, num_splits),
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        output,
        mid_o,
        mid_lse,
        row_blocks,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(2),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(2),
        v_cache.stride(1),
        page_table.stride(0),
        output.stride(0),
        output.stride(1),
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        softmax_scale * _LOG2E,
        GROUP_SIZE=group_size,
        WINDOW_LEFT=window_left,
        HEAD_DIM=head_dim,
        BLOCK_N=page_size,
        IS_FP8=is_fp8,
        WAVES=waves,
        WAVE_ROW_TILES=wave_row_tiles,
        NUM_STAGES=NUM_STAGES,
        SPLIT=split,
        num_warps=waves,
    )
    if split:
        # The decode merge without its output gate: extend leaves the gate
        # to its caller.
        run_gluon_mha_decode_paged_reduce_gfx1250(
            mid_o, mid_lse, output, None, None, launch=launch
        )
    return output
