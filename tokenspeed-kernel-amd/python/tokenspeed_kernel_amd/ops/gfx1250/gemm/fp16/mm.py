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

"""Dense16 WMMA GEMM epilogues for gfx1250."""

from __future__ import annotations

import dataclasses
import functools

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_stores
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx1250.tdm import tensor_wait

_LARGEM_MIN_M = 512
_LARGEM_BLOCK_M_CROSSOVER = 12288
_LARGEM_WIDE_N = 3072
# From this many rows the 256 x 256 warp pipeline tile fills the device.
_LARGEM_WIDE_M = 4096
_LARGEM_BLOCK_K = 128
_LARGEM_WARP_PIPELINE_GROUP_M = 4
_LARGEM_WARP_PIPELINE_MIN_N = 1536
# A 2 x 2 CTA cluster multicasts each A and B panel to two CTAs, halving
# their L2 reads; it measured best across the K3 shapes, ragged ones included.
_LARGEM_WARP_PIPELINE_CLUSTER = (2, 2)
# MI450 has eight XCDs, each with its own L2; workgroups are dispatched
# round-robin over them.
_LARGEM_NUM_XCDS = 8
# CUs of one gfx1250 XCD; a compute partition (CPX, DPX) exposes fewer XCDs.
_CUS_PER_XCD = 32
# Row tiles up to this tall keep the dispatch order rather than XCD-local
# placement (_dense_xcd_tile). MI455X, cold weights, graph replay, Muse Spark
# projections (us, dispatch order -> XCD-local): 8 and 16 rows of 16-row
# tiles QKV 8.7 -> 9.3, 9.4 -> 9.9 and 8192 x 4096 8.0 -> 8.7, 8.5 -> 9.3;
# 32 to 256 rows every projection kept or gained, up to 4.6 us a layer.
_DISPATCH_ORDER_MAX_BLOCK_M = 16
_DENSE_M64_MIN_M = 17
# Up to this many rows the multi-row tile is 32 rows tall; see _dense_row_tile.
_DENSE_ROW_TILE_32_MAX_M = 32
_DENSE_MAX_M = 64
_DENSE_M64_MAX_N = 8192
# This package runs on gfx1250, and that part has 256 CUs.
_NUM_CUS = 256
_REDUCE_BLOCK_N = 512
_MID_M_SPLIT_K = (5, 4, 2)
_LDS_BYTES = 320 * 1024
# Requested TDM buffers; _dense_num_buffers caps them by K and LDS.
_DENSE_BUFFERS = 8
# Long K partitions otherwise expand into tens of thousands of WMMAs.
_DENSE_UNROLL_LIMIT: gl.constexpr = gl.constexpr(160)
# Paired gate+up holds two B rings alongside one A ring; six stages fit one
# resident program in LDS with room to spare and measured best on MI455X.
_PAIRED_SILU_BUFFERS = 6
_WARP_BASES_1 = ()
_WARP_BASES_2 = ((0, 1),)
_WARP_BASES_M2 = ((1, 0),)
_WARP_BASES_M4 = ((1, 0), (2, 0))
_WARP_BASES_M8 = ((1, 0), (2, 0), (4, 0))
_WARP_BASES_4 = ((0, 1), (1, 0))
_WARP_BASES_8 = ((0, 1), (1, 0), (2, 0))
_WARP_BASES_N8 = ((0, 1), (0, 2), (0, 4))
_WARP_BASES_N4 = ((0, 1), (0, 2))
# Narrow-N, long-K decode tiles; see _use_wide_split_tiles.
_WIDE_BLOCK_N = 64
_WIDE_BUFFERS = 6
_WIDE_MIN_K = 8192
_LARGEM_SHAPES = {
    (512, 3072),
    (768, 7168),
    (1536, 7168),
    (1536, 2304),
    (3584, 7168),
    (4224, 7168),
    (7168, 1536),
    (7168, 2112),
    (7168, 3584),
    (7168, 6288),
    (7168, 8448),
}


def use_gluon_largem_gfx1250(m: int, k: int, n: int) -> bool:
    """Return whether CDNA5 large-M WMMA accepts this K3 projection shape."""

    return m >= _LARGEM_MIN_M and (k, n) in _LARGEM_SHAPES


def _wmma_tdm_dense_launch_metadata(grid, kernel, args):
    """Report dense WMMA work, partial or output stores, and add3 operand reads."""
    m = args["ACTUAL_M"]
    n = args["N"] * args["GROUPS"]
    k = args["K"]
    split_k = args["SPLIT_K"]
    output = args["partial_ptr"] if split_k > 1 else args["out_ptr"]
    addends = 2 if args["ADD3"] else 0
    return {
        "name": kernel.name,
        "flops16": 2 * m * n * k,
        "bytes": grid[0] * m * k * args["a_ptr"].element_size()
        + grid[2] * n * k * args["b_ptr"].element_size()
        + split_k * m * n * output.element_size()
        + addends * m * n * args["out_ptr"].element_size(),
    }


@gluon.jit
def _dense_xcd_tile(pid_n, pid_split, pid_m, grid_n, grid_split, grid_m, NUM_XCDS):
    """Return the ``(column, split, row)`` tile of a dense program.

    Programs are dispatched round-robin over the XCDs in linear order, column
    fastest. Each XCD takes a contiguous run of tiles that lists every row
    tile of a column (and split) together, so the row tiles that read one
    weight tile share that XCD's L2. Every grid size maps one to one; one XCD
    keeps the dispatch order. Only the program placement changes, so the
    result is bitwise the same.
    """
    if NUM_XCDS > 1:
        linear = pid_n + grid_n * (pid_split + grid_split * pid_m)
        tiles = grid_n * grid_split * grid_m
        xcd = linear % NUM_XCDS
        tile = (
            xcd * (tiles // NUM_XCDS)
            + gl.minimum(xcd, tiles % NUM_XCDS)
            + linear // NUM_XCDS
        )
        column = tile // grid_m
        pid_m = tile % grid_m
        pid_n = column % grid_n
        pid_split = column // grid_n
    return pid_n, pid_split, pid_m


@gluon.jit
def _dense_wait(OUTSTANDING: gl.constexpr, STAGES: gl.constexpr):
    if STAGES > _DENSE_UNROLL_LIMIT:
        # The compiler can recount a TDM wait across a loop as zero.
        tensor_wait(OUTSTANDING)
        # The wait retires only this wave's loads. Other waves also write
        # the tile that the next LDS reads consume.
        gl.barrier()
    else:
        gl.amd.cdna5.tdm.async_wait(OUTSTANDING)


@gluon.jit
def _dense_k_steps(
    a_desc,
    b_desc,
    a_smem,
    b_smem,
    k_base,
    sums,
    operands,
    dot_layout_a: gl.constexpr,
    dot_layout_b: gl.constexpr,
    half_k: gl.constexpr,
    STAGE_K: gl.constexpr,
    HALF_STAGES: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    num_k_tiles: gl.constexpr,
    START: gl.constexpr,
    END: gl.constexpr,
):
    """Consume a full ring period or the final stages of one K partition."""
    acc, acc_hi = sums
    a_lo, b_lo = operands[0], operands[1]
    if not HALF_STAGES:
        a_hi, b_hi = operands[2], operands[3]
    for tile in gl.static_range(START, END):
        if tile + NUM_BUFFERS - 1 < num_k_tiles:
            # This buffer held stage - 1, which is already in registers.
            offset = (k_base + tile + NUM_BUFFERS - 1) * STAGE_K
            buffer = (tile + NUM_BUFFERS - 1) % NUM_BUFFERS
            gl.amd.cdna5.tdm.async_load(a_desc, [0, offset], a_smem.index(buffer))
            gl.amd.cdna5.tdm.async_load(b_desc, [0, offset], b_smem.index(buffer))
        if tile + 1 < num_k_tiles:
            # Wait for tile + 1 only; later tiles' A/B pairs stay in flight.
            _dense_wait(
                2 * (min(tile + NUM_BUFFERS - 1, num_k_tiles - 1) - tile - 1),
                num_k_tiles,
            )
            buffer = (tile + 1) % NUM_BUFFERS
            next_a_lo = (
                a_smem.index(buffer).slice(0, half_k, 1).load(layout=dot_layout_a)
            )
            next_b_lo = (
                b_smem.index(buffer)
                .slice(0, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            if not HALF_STAGES:
                next_a_hi = (
                    a_smem.index(buffer)
                    .slice(half_k, half_k, 1)
                    .load(layout=dot_layout_a)
                )
                next_b_hi = (
                    b_smem.index(buffer)
                    .slice(half_k, half_k, 1)
                    .permute([1, 0])
                    .load(layout=dot_layout_b)
                )
        if not HALF_STAGES:
            acc = gl.amd.cdna5.wmma(a_lo, b_lo, acc)
            acc_hi = gl.amd.cdna5.wmma(a_hi, b_hi, acc_hi)
        elif tile % 2 == 0:
            acc = gl.amd.cdna5.wmma(a_lo, b_lo, acc)
        else:
            acc_hi = gl.amd.cdna5.wmma(a_lo, b_lo, acc_hi)
        if tile + 1 < num_k_tiles:
            a_lo = next_a_lo
            b_lo = next_b_lo
            if not HALF_STAGES:
                a_hi = next_a_hi
                b_hi = next_b_hi
    if HALF_STAGES:
        return (acc, acc_hi), (a_lo, b_lo)
    else:
        return (acc, acc_hi), (a_lo, b_lo, a_hi, b_hi)


@gluon.jit
def _head_prologue_rows(
    partial_ptr,
    split_stride,
    partial_row_stride,
    rows_m,
    cols,
    row_mask,
    SPLIT_K: gl.constexpr,
    REDUCE_FROM_ZERO: gl.constexpr,
):
    """One head's BF16 projection rows from its FP32 split-K partials, summed
    in split order (from zero as the separate reduction, or from the first
    split as the fused one), widened back to FP32. One unsplit tile stores
    its accumulator as the plain GEMM does."""
    offs = (rows_m[:, None] * partial_row_stride + cols[None, :]).to(gl.int32)
    total = gl.amd.cdna5.buffer_load(
        partial_ptr, offs, mask=row_mask[:, None], other=0.0, cache=".cg"
    )
    if SPLIT_K > 1:
        if REDUCE_FROM_ZERO:
            # 0 + p0 turns a -0.0 into +0.0, as the separate reduction does.
            total = 0.0 + total
        for split in gl.static_range(1, SPLIT_K):
            total += gl.amd.cdna5.buffer_load(
                partial_ptr,
                split * split_stride + offs,
                mask=row_mask[:, None],
                other=0.0,
                cache=".cg",
            )
    return total.to(gl.bfloat16).to(gl.float32)


@gluon.jit
def _dense_head_prologue(
    acc,
    tile_m,
    tile_n,
    mask,
    pid_m,
    pid_n,
    pid_split,
    partial_ptr,
    split_stride,
    partial_row_stride,
    counter_ptr,
    q_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slots_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    ACTUAL_M,
    num_rows,
    cos_sin_stride,
    cache_stride_p,
    cache_stride_s,
    cache_stride_h,
    cache_page_size,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT_K: gl.constexpr,
    NUM_Q_HEADS: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    EPS: gl.constexpr,
    REDUCE_FROM_ZERO: gl.constexpr,
    ROW_LANES: gl.constexpr,
):
    """The GQA prologue of the qkv projection's heads, in the last program of
    each head: :func:`triton_gqa_prologue`'s bytes for a per-head RMSNorm (no
    rounding before RoPE), NEOX RoPE over the whole head and a native cache.

    Every program stores its FP32 partial; the last of a head's column tiles
    and K splits sums them in split order, from zero as the separate
    reduction does (REDUCE_FROM_ZERO) or from the first split as the fused
    one does, rounds each element to BF16 as the dense GEMM stores its
    output, then normalizes, rotates and stores. The
    layouts are the Triton kernel's for the token count (a row over
    ROW_LANES lanes), so each row's sum of squares adds in its order.
    """
    tile_offsets = (tile_m[:, None] * partial_row_stride + tile_n[None, :]).to(gl.int32)
    gl.amd.cdna5.buffer_store(
        acc,
        partial_ptr,
        pid_split * split_stride + tile_offsets,
        mask=mask,
        cache=".cg",
    )
    # Drain every wave's stores, then announce the partial (as the fused reduction).
    wait_stores()
    gl.barrier()
    TILES: gl.constexpr = HEAD_DIM // BLOCK_N
    head = pid_n // TILES
    NUM_HEADS: gl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    counter = pid_m * NUM_HEADS + head
    old = gl.atomic_add(counter_ptr + counter, 1, sem="relaxed", scope="gpu")
    if old == TILES * SPLIT_K - 1:
        gl.store(counter_ptr + counter, 0)
        H: gl.constexpr = HEAD_DIM // 2
        nw: gl.constexpr = gl.num_warps()
        # The Triton prologue's layouts for this token count: a row over
        # ROW_LANES lanes, so its sum of squares adds in that order.
        rows_layout: gl.constexpr = gl.BlockedLayout(
            [1, HEAD_DIM // ROW_LANES], [32 // ROW_LANES, ROW_LANES], [nw, 1], [1, 0]
        )
        pairs_layout: gl.constexpr = gl.BlockedLayout(
            [1, H // ROW_LANES], [32 // ROW_LANES, ROW_LANES], [nw, 1], [1, 0]
        )
        off_m = pid_m * BLOCK_M
        rows_m = off_m + gl.arange(0, BLOCK_M, gl.SliceLayout(1, rows_layout))
        row_mask = rows_m < ACTUAL_M
        pair_m = off_m + gl.arange(0, BLOCK_M, gl.SliceLayout(1, pairs_layout))
        pair_mask = pair_m < ACTUAL_M
        offs = gl.arange(0, HEAD_DIM, gl.SliceLayout(0, rows_layout))
        half = gl.arange(0, H, gl.SliceLayout(0, pairs_layout))
        base = head * HEAD_DIM
        rows = _head_prologue_rows(
            partial_ptr,
            split_stride,
            partial_row_stride,
            rows_m,
            base + offs,
            row_mask,
            SPLIT_K,
            REDUCE_FROM_ZERO,
        )
        # The Triton prologue writes rows below both the token and the slot count.
        write_mask = pair_mask & (pair_m < num_rows)
        slot = gl.load(slots_ptr + pair_m, mask=write_mask, other=0).to(gl.int64)
        if head < NUM_Q_HEADS + NUM_KV_HEADS:
            x1 = _head_prologue_rows(
                partial_ptr,
                split_stride,
                partial_row_stride,
                pair_m,
                base + half,
                pair_mask,
                SPLIT_K,
                REDUCE_FROM_ZERO,
            )
            x2 = _head_prologue_rows(
                partial_ptr,
                split_stride,
                partial_row_stride,
                pair_m,
                base + H + half,
                pair_mask,
                SPLIT_K,
                REDUCE_FROM_ZERO,
            )
            position = gl.load(positions_ptr + pair_m, mask=pair_mask, other=0)
            table = (
                cos_sin_ptr
                + position.to(gl.int64)[:, None] * cos_sin_stride
                + half[None, :]
            )
            # FP32 tables; the request check refuses others.
            cos = gl.load(table, mask=pair_mask[:, None], other=0.0)
            sin = gl.load(table + H, mask=pair_mask[:, None], other=0.0)
            inv_rms = gl.rsqrt(gl.sum(rows * rows, axis=1) / HEAD_DIM + EPS)
            inv_pairs = gl.convert_layout(inv_rms, gl.SliceLayout(1, pairs_layout))
            if head < NUM_Q_HEADS:
                w1 = gl.load(q_weight_ptr + half).to(gl.float32)
                w2 = gl.load(q_weight_ptr + H + half).to(gl.float32)
            else:
                w1 = gl.load(k_weight_ptr + half).to(gl.float32)
                w2 = gl.load(k_weight_ptr + H + half).to(gl.float32)
            x1 = x1 * inv_pairs[:, None] * w1[None, :]
            x2 = x2 * inv_pairs[:, None] * w2[None, :]
            # The association of the Triton prologue and the CUDA embedding.rope kernel.
            o1 = gl.fma(x1, cos, -x2 * sin)
            o2 = gl.fma(x2, cos, x1 * sin)
            if head < NUM_Q_HEADS:
                q_rows = (
                    q_out_ptr
                    + pair_m.to(gl.int64)[:, None] * (NUM_Q_HEADS * HEAD_DIM)
                    + base
                )
                gl.store(
                    q_rows + half[None, :], o1.to(gl.bfloat16), mask=pair_mask[:, None]
                )
                gl.store(
                    q_rows + H + half[None, :],
                    o2.to(gl.bfloat16),
                    mask=pair_mask[:, None],
                )
            else:
                kv_head = head - NUM_Q_HEADS
                k_rows = (
                    k_cache_ptr
                    + (slot // cache_page_size) * cache_stride_p
                    + (slot % cache_page_size) * cache_stride_s
                    + kv_head * cache_stride_h
                )
                gl.store(
                    k_rows[:, None] + half[None, :],
                    o1.to(gl.bfloat16),
                    mask=write_mask[:, None],
                )
                gl.store(
                    k_rows[:, None] + H + half[None, :],
                    o2.to(gl.bfloat16),
                    mask=write_mask[:, None],
                )
        else:
            kv_head = head - NUM_Q_HEADS - NUM_KV_HEADS
            write_rows = row_mask & (rows_m < num_rows)
            v_slot = gl.load(slots_ptr + rows_m, mask=write_rows, other=0).to(gl.int64)
            v_rows = (
                v_cache_ptr
                + (v_slot // cache_page_size) * cache_stride_p
                + (v_slot % cache_page_size) * cache_stride_s
                + kv_head * cache_stride_h
            )
            gl.store(
                v_rows[:, None] + offs[None, :],
                rows.to(gl.bfloat16),
                mask=write_rows[:, None],
            )


@gluon.jit(
    launch_metadata=_wmma_tdm_dense_launch_metadata,
    # The KV cache pointers and the write-slot count are not specialized, as
    # in the Triton GQA prologue: the KV arena is sized after warm-up, and the
    # slot count follows the batch.
    do_not_specialize=[
        "ACTUAL_M",
        "split_stride",
        "k_cache_ptr",
        "v_cache_ptr",
        "num_rows",
    ],
)
def _wmma_tdm_dense_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_om,
    stride_on,
    partial_ptr,
    split_stride,
    partial_row_stride,
    counter_ptr,
    addend_a_ptr,
    addend_b_ptr,
    stride_addend_am,
    stride_addend_bm,
    stride_ag,
    stride_bg,
    stride_og,
    ACTUAL_M,
    N,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGE_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    K: gl.constexpr,
    SPLIT_K: gl.constexpr,
    WARP_BASES: gl.constexpr,
    EVEN_N: gl.constexpr,
    ADD3: gl.constexpr,
    GROUPS: gl.constexpr,
    FUSED_REDUCE: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    SILU_AND_MUL: gl.constexpr = False,
    REDUCE_FROM_ZERO: gl.constexpr = False,
    q_out_ptr=None,
    k_cache_ptr=None,
    v_cache_ptr=None,
    slots_ptr=None,
    q_weight_ptr=None,
    k_weight_ptr=None,
    cos_sin_ptr=None,
    positions_ptr=None,
    num_rows=0,
    cos_sin_stride=0,
    cache_stride_p=0,
    cache_stride_s=0,
    cache_stride_h=0,
    cache_page_size=1,
    HEAD_PROLOGUE: gl.constexpr = False,
    NUM_Q_HEADS: gl.constexpr = 0,
    NUM_KV_HEADS: gl.constexpr = 0,
    HEAD_DIM: gl.constexpr = 0,
    EPS: gl.constexpr = 0.0,
    ROW_LANES: gl.constexpr = 32,
):
    """CDNA5 dense projection with an optional add3 epilogue.

    Program ``(n, split, m)`` owns one BLOCK_M-row, BLOCK_N-column output tile
    over one K partition, so B streams once per row tile. WARP_BASES places the
    warps on 16x16 WMMA tiles; the tiles they leave repeat in registers. Rows
    past ACTUAL_M and, unless EVEN_N, columns past N load as zero and are not
    stored. A single partition stores in ``out_ptr``'s dtype; several store
    FP32 partials for a separate reduction.

    ``GROUPS > 1`` runs that many independent GEMMs in one launch: axis 0 holds
    every group's column tiles, group g reads A, B and writes the output at
    element offsets g * stride_ag/bg/og, and its partials are columns
    [g * N, (g + 1) * N) of ``GROUPS * N``-wide partial rows.
    """
    pid_n, pid_split, pid_m = _dense_xcd_tile(
        gl.program_id(0),
        gl.program_id(1),
        gl.program_id(2),
        gl.num_programs(0),
        gl.num_programs(1),
        gl.num_programs(2),
        NUM_XCDS,
    )
    # The fused reduction counts a tile's splits at its (row, column) tile.
    tile_id = pid_m * gl.num_programs(0) + pid_n
    off_m = pid_m * BLOCK_M
    if GROUPS > 1:
        n_tiles = gl.cdiv(N, BLOCK_N)
        group = pid_n // n_tiles
        pid_n = pid_n % n_tiles
        a_ptr += group * stride_ag
        b_ptr += group * stride_bg
        out_ptr += group * stride_og
        partial_ptr += group * N

    gl.static_assert(
        BLOCK_M == 16 or BLOCK_M == 32 or BLOCK_M == 64 or BLOCK_M == 128,
        "row tile is 16, 32, 64 or 128 rows",
    )
    gl.static_assert(
        BLOCK_N == 16 or BLOCK_N == 32 or BLOCK_N == 64 or BLOCK_N == 128,
        "column tile is one, two, four or eight WMMA output tiles",
    )
    gl.static_assert(
        BLOCK_K == 128 or BLOCK_K == 256, "candidate uses 128- or 256-wide K tiles"
    )
    gl.static_assert(K % BLOCK_K == 0, "K must tile exactly into BLOCK_K")
    gl.static_assert((K // BLOCK_K) % SPLIT_K == 0, "split-K must divide the K tiles")
    gl.static_assert(
        STAGE_K == BLOCK_K or 2 * STAGE_K == BLOCK_K,
        "a TDM stage holds a whole K tile or one half of it",
    )
    gl.static_assert(not ADD3 or SPLIT_K == 1, "add3 needs the complete K sum")

    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=WARP_BASES,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    shared_layout_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[STAGE_K, 8]], [BLOCK_M, STAGE_K], [1, 0]
    )
    shared_layout_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[STAGE_K, 8]], [BLOCK_N, STAGE_K], [1, 0]
    )

    a_smem = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_M, STAGE_K],
        shared_layout_a,
    )
    b_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_N, STAGE_K],
        shared_layout_b,
    )
    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr + off_m * stride_am,
        shape=(ACTUAL_M - off_m, K),
        strides=(stride_am, stride_ak),
        block_shape=(BLOCK_M, STAGE_K),
        layout=shared_layout_a,
    )
    if EVEN_N:
        b_rows = BLOCK_N
    else:
        b_rows = N - pid_n * BLOCK_N
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_bn,
        shape=(b_rows, K),
        strides=(stride_bn, stride_bk),
        block_shape=(BLOCK_N, STAGE_K),
        layout=shared_layout_b,
    )

    # A stage is one A and one B TDM load into buffer stage % NUM_BUFFERS;
    # NUM_BUFFERS - 1 stages stay in flight ahead of the one being read.
    # Half-tile stages put more of the same LDS in flight.
    HALF_STAGES: gl.constexpr = STAGE_K < BLOCK_K
    num_k_tiles: gl.constexpr = K // STAGE_K // SPLIT_K
    k_base = pid_split * num_k_tiles
    for tile in gl.static_range(min(NUM_BUFFERS - 1, num_k_tiles)):
        offset = (k_base + tile) * STAGE_K
        gl.amd.cdna5.tdm.async_load(a_desc, [0, offset], a_smem.index(tile))
        gl.amd.cdna5.tdm.async_load(b_desc, [0, offset], b_smem.index(tile))

    # The loop reads stage t + 1 from LDS while stage t's WMMAs run, and
    # splits each K tile into two halves with separate accumulators, so
    # neither the LDS latency nor one long dependent WMMA chain serializes a
    # tile. Half-tile stages alternate the two accumulators, which keeps the
    # WMMA chains, and so the result, of whole-tile stages.
    half_k: gl.constexpr = BLOCK_K // 2
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    acc_hi = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    _dense_wait(2 * (min(NUM_BUFFERS - 1, num_k_tiles) - 1), num_k_tiles)
    a_lo = a_smem.index(0).slice(0, half_k, 1).load(layout=dot_layout_a)
    b_lo = b_smem.index(0).slice(0, half_k, 1).permute([1, 0]).load(layout=dot_layout_b)
    if not HALF_STAGES:
        a_hi = a_smem.index(0).slice(half_k, half_k, 1).load(layout=dot_layout_a)
        b_hi = (
            b_smem.index(0)
            .slice(half_k, half_k, 1)
            .permute([1, 0])
            .load(layout=dot_layout_b)
        )
        operands = (a_lo, b_lo, a_hi, b_hi)
    else:
        operands = (a_lo, b_lo)

    # Begin each iteration at ring slot zero and, for half stages, on the
    # low accumulator. Only the drain may run out of stages to prefetch.
    period: gl.constexpr = NUM_BUFFERS * (2 if HALF_STAGES and NUM_BUFFERS % 2 else 1)
    drain: gl.constexpr = (
        (num_k_tiles - NUM_BUFFERS + 1) // period * period
        if num_k_tiles > _DENSE_UNROLL_LIMIT
        else 0
    )
    sums = (acc, acc_hi)
    gl.static_assert(drain <= num_k_tiles - NUM_BUFFERS + 1)
    if drain > 0:
        for start in range(0, drain, period):
            sums, operands = _dense_k_steps(
                a_desc,
                b_desc,
                a_smem,
                b_smem,
                k_base + start,
                sums,
                operands,
                dot_layout_a,
                dot_layout_b,
                half_k,
                STAGE_K,
                HALF_STAGES,
                NUM_BUFFERS,
                num_k_tiles,
                0,
                period,
            )
    sums, _ = _dense_k_steps(
        a_desc,
        b_desc,
        a_smem,
        b_smem,
        k_base,
        sums,
        operands,
        dot_layout_a,
        dot_layout_b,
        half_k,
        STAGE_K,
        HALF_STAGES,
        NUM_BUFFERS,
        num_k_tiles,
        drain,
        num_k_tiles,
    )
    acc = sums[0] + sums[1]
    gl.amd.cdna5.tdm.async_wait(0)

    tile_m = off_m + gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma_layout))
    offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma_layout))
    tile_n = pid_n * BLOCK_N + offs_n
    mask = tile_m[:, None] < ACTUAL_M
    if not EVEN_N:
        mask = mask & (tile_n[None, :] < N)
    if SPLIT_K == 1 and not SILU_AND_MUL and not HEAD_PROLOGUE:
        output_offsets = (tile_m[:, None] * stride_om + tile_n[None, :] * stride_on).to(
            gl.int32
        )
        result = acc.to(out_ptr.dtype.element_ty)
        if ADD3:
            # Preserve the materialized BF16 projection boundary used by torch.mm.
            addend_a = gl.amd.cdna5.buffer_load(
                addend_a_ptr,
                (tile_m[:, None] * stride_addend_am + tile_n[None, :]).to(gl.int32),
                mask=mask,
            )
            addend_b = gl.amd.cdna5.buffer_load(
                addend_b_ptr,
                (tile_m[:, None] * stride_addend_bm + tile_n[None, :]).to(gl.int32),
                mask=mask,
            )
            result = (result + addend_a + addend_b).to(gl.bfloat16)
        gl.amd.cdna5.buffer_store(result, out_ptr, output_offsets, mask=mask)
    elif HEAD_PROLOGUE:
        gl.static_assert(
            GROUPS == 1 and EVEN_N and HEAD_DIM % BLOCK_N == 0,
            "HEAD_PROLOGUE needs ungrouped column tiles that tile each head",
        )
        _dense_head_prologue(
            acc,
            tile_m,
            tile_n,
            mask,
            pid_m,
            pid_n,
            pid_split,
            partial_ptr,
            split_stride,
            partial_row_stride,
            counter_ptr,
            q_out_ptr,
            k_cache_ptr,
            v_cache_ptr,
            slots_ptr,
            q_weight_ptr,
            k_weight_ptr,
            cos_sin_ptr,
            positions_ptr,
            ACTUAL_M,
            num_rows,
            cos_sin_stride,
            cache_stride_p,
            cache_stride_s,
            cache_stride_h,
            cache_page_size,
            BLOCK_M,
            BLOCK_N,
            SPLIT_K,
            NUM_Q_HEADS,
            NUM_KV_HEADS,
            HEAD_DIM,
            EPS,
            REDUCE_FROM_ZERO,
            ROW_LANES,
        )
    elif SILU_AND_MUL:
        gl.static_assert(
            GROUPS == 1 and EVEN_N,
            "SILU_AND_MUL requires ungrouped even column tiles",
        )
        tile_offsets = (tile_m[:, None] * partial_row_stride + tile_n[None, :]).to(
            gl.int32
        )
        partial_offsets = pid_split * split_stride + tile_offsets
        gl.amd.cdna5.buffer_store(
            acc, partial_ptr, partial_offsets, mask=mask, cache=".cg"
        )
        wait_stores()
        gl.barrier()
        half_n = N // 2
        half_tiles = half_n // BLOCK_N
        pair_n = pid_n % half_tiles
        pair_tile_id = pid_m * half_tiles + pair_n
        old = gl.atomic_add(counter_ptr + pair_tile_id, 1, sem="relaxed", scope="gpu")
        if old == 2 * SPLIT_K - 1:
            gl.store(counter_ptr + pair_tile_id, 0)
            gate_cols = pair_n * BLOCK_N + offs_n
            gate_offs = (tile_m[:, None] * partial_row_stride + gate_cols[None, :]).to(
                gl.int32
            )
            up_offs = gate_offs + half_n
            if REDUCE_FROM_ZERO and SPLIT_K > 1:
                total_gate = gl.zeros(
                    (BLOCK_M, BLOCK_N), dtype=gl.float32, layout=wmma_layout
                )
                total_up = gl.zeros(
                    (BLOCK_M, BLOCK_N), dtype=gl.float32, layout=wmma_layout
                )
                for split in gl.static_range(SPLIT_K):
                    total_gate += gl.amd.cdna5.buffer_load(
                        partial_ptr,
                        split * split_stride + gate_offs,
                        mask=mask,
                        other=0.0,
                        cache=".cg",
                    )
                    total_up += gl.amd.cdna5.buffer_load(
                        partial_ptr,
                        split * split_stride + up_offs,
                        mask=mask,
                        other=0.0,
                        cache=".cg",
                    )
            else:
                total_gate = gl.amd.cdna5.buffer_load(
                    partial_ptr, gate_offs, mask=mask, other=0.0, cache=".cg"
                )
                total_up = gl.amd.cdna5.buffer_load(
                    partial_ptr, up_offs, mask=mask, other=0.0, cache=".cg"
                )
                for split in gl.static_range(1, SPLIT_K):
                    total_gate += gl.amd.cdna5.buffer_load(
                        partial_ptr,
                        split * split_stride + gate_offs,
                        mask=mask,
                        other=0.0,
                        cache=".cg",
                    )
                    total_up += gl.amd.cdna5.buffer_load(
                        partial_ptr,
                        split * split_stride + up_offs,
                        mask=mask,
                        other=0.0,
                        cache=".cg",
                    )
            # Round gate and up to BF16 before SiLU*up so output matches
            # unfused gate_up_proj (BF16) + silu_and_mul bit for bit.
            gate = total_gate.to(gl.bfloat16).to(gl.float32)
            up = total_up.to(gl.bfloat16).to(gl.float32)
            silu_out = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(
                out_ptr.dtype.element_ty
            )
            output_offsets = (
                tile_m[:, None] * stride_om + gate_cols[None, :] * stride_on
            ).to(gl.int32)
            gl.amd.cdna5.buffer_store(silu_out, out_ptr, output_offsets, mask=mask)
    else:
        tile_offsets = (tile_m[:, None] * partial_row_stride + tile_n[None, :]).to(
            gl.int32
        )
        partial_offsets = pid_split * split_stride + tile_offsets
        if not FUSED_REDUCE:
            gl.amd.cdna5.buffer_store(acc, partial_ptr, partial_offsets, mask=mask)
        else:
            # ".cg" stores and loads work at device scope, so the last program
            # does not read another program's partial stale from a
            # non-coherent cache, whichever XCD wrote it.
            gl.amd.cdna5.buffer_store(
                acc, partial_ptr, partial_offsets, mask=mask, cache=".cg"
            )
            # Every wave drains its own stores, and the barrier orders all of
            # them before the relaxed counter bump that announces the partial.
            wait_stores()
            gl.barrier()
            old = gl.atomic_add(counter_ptr + tile_id, 1, sem="relaxed", scope="gpu")
            if old == SPLIT_K - 1:
                # Every other partition has arrived; rearm for the next launch.
                gl.store(counter_ptr + tile_id, 0)
                # Sum in split order, as the separate reduction does, so the
                # result does not depend on the arrival order.
                total = gl.amd.cdna5.buffer_load(
                    partial_ptr, tile_offsets, mask=mask, other=0.0, cache=".cg"
                )
                for split in gl.static_range(1, SPLIT_K):
                    total += gl.amd.cdna5.buffer_load(
                        partial_ptr,
                        split * split_stride + tile_offsets,
                        mask=mask,
                        other=0.0,
                        cache=".cg",
                    )
                output_offsets = (
                    tile_m[:, None] * stride_om + tile_n[None, :] * stride_on
                ).to(gl.int32)
                gl.amd.cdna5.buffer_store(
                    total.to(out_ptr.dtype.element_ty),
                    out_ptr,
                    output_offsets,
                    mask=mask,
                )


def _wmma_tdm_dense_paired_silu_launch_metadata(grid, kernel, args):
    """Report paired gate+up dense WMMA work and BF16 output stores to Proton."""
    m = args["ACTUAL_M"]
    half_n = args["HALF_N"]
    k = args["K"]
    return {
        "name": kernel.name,
        "flops16": 2 * m * (2 * half_n) * k,
        "bytes": grid[0] * m * k * args["a_ptr"].element_size()
        + grid[2] * (2 * half_n) * k * args["b_ptr"].element_size()
        + m * half_n * args["out_ptr"].element_size(),
    }


@gluon.jit(
    launch_metadata=_wmma_tdm_dense_paired_silu_launch_metadata,
    do_not_specialize=["ACTUAL_M"],
)
def _wmma_tdm_dense_paired_silu_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_om,
    stride_on,
    ACTUAL_M,
    HALF_N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    K: gl.constexpr,
    WARP_BASES: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Single-CTA in-register paired gate+up BF16 GEMV + SwiGLU (SPLIT_K=1).

    Each program computes one ``BLOCK_N`` tile of the gate half and the
    matching ``BLOCK_N`` tile of the up half while reading ``A`` once, then
    rounds both halves to BF16 and applies ``silu(gate) * up`` directly in
    registers with zero global partials or atomic counters. The accumulation
    and epilogue order match ``silu_and_mul(mm(A, B))`` bit for bit.
    """
    pid_n, _, pid_m = _dense_xcd_tile(
        gl.program_id(0),
        0,
        gl.program_id(2),
        gl.num_programs(0),
        1,
        gl.num_programs(2),
        NUM_XCDS,
    )
    off_m = pid_m * BLOCK_M

    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=WARP_BASES,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    shared_layout_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [BLOCK_M, BLOCK_K], [1, 0]
    )
    shared_layout_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [BLOCK_N, BLOCK_K], [1, 0]
    )

    a_smem = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_M, BLOCK_K],
        shared_layout_a,
    )
    bg_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_N, BLOCK_K],
        shared_layout_b,
    )
    bu_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_N, BLOCK_K],
        shared_layout_b,
    )

    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr + off_m.to(gl.int64) * stride_am,
        shape=(ACTUAL_M - off_m, K),
        strides=(stride_am, stride_ak),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=shared_layout_a,
    )
    gate_col0 = (pid_n * BLOCK_N).to(gl.int64)
    bg_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + gate_col0 * stride_bn,
        shape=(BLOCK_N, K),
        strides=(stride_bn, stride_bk),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=shared_layout_b,
    )
    bu_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + (gate_col0 + HALF_N) * stride_bn,
        shape=(BLOCK_N, K),
        strides=(stride_bn, stride_bk),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=shared_layout_b,
    )

    num_k_tiles: gl.constexpr = K // BLOCK_K
    for tile in gl.static_range(min(NUM_BUFFERS - 1, num_k_tiles)):
        offset = tile * BLOCK_K
        gl.amd.cdna5.tdm.async_load(a_desc, [0, offset], a_smem.index(tile))
        gl.amd.cdna5.tdm.async_load(bg_desc, [0, offset], bg_smem.index(tile))
        gl.amd.cdna5.tdm.async_load(bu_desc, [0, offset], bu_smem.index(tile))

    half_k: gl.constexpr = BLOCK_K // 2
    acc_g_lo = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    acc_g_hi = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    acc_u_lo = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    acc_u_hi = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)

    gl.amd.cdna5.tdm.async_wait(3 * (min(NUM_BUFFERS - 1, num_k_tiles) - 1))
    a_lo = a_smem.index(0).slice(0, half_k, 1).load(layout=dot_layout_a)
    a_hi = a_smem.index(0).slice(half_k, half_k, 1).load(layout=dot_layout_a)
    bg_lo = (
        bg_smem.index(0).slice(0, half_k, 1).permute([1, 0]).load(layout=dot_layout_b)
    )
    bg_hi = (
        bg_smem.index(0)
        .slice(half_k, half_k, 1)
        .permute([1, 0])
        .load(layout=dot_layout_b)
    )
    bu_lo = (
        bu_smem.index(0).slice(0, half_k, 1).permute([1, 0]).load(layout=dot_layout_b)
    )
    bu_hi = (
        bu_smem.index(0)
        .slice(half_k, half_k, 1)
        .permute([1, 0])
        .load(layout=dot_layout_b)
    )

    for tile in gl.static_range(num_k_tiles):
        if tile + NUM_BUFFERS - 1 < num_k_tiles:
            offset = (tile + NUM_BUFFERS - 1) * BLOCK_K
            buf = (tile + NUM_BUFFERS - 1) % NUM_BUFFERS
            gl.amd.cdna5.tdm.async_load(a_desc, [0, offset], a_smem.index(buf))
            gl.amd.cdna5.tdm.async_load(bg_desc, [0, offset], bg_smem.index(buf))
            gl.amd.cdna5.tdm.async_load(bu_desc, [0, offset], bu_smem.index(buf))
        if tile + 1 < num_k_tiles:
            gl.amd.cdna5.tdm.async_wait(
                3 * (min(tile + NUM_BUFFERS - 1, num_k_tiles - 1) - tile - 1)
            )
            buf = (tile + 1) % NUM_BUFFERS
            next_a_lo = a_smem.index(buf).slice(0, half_k, 1).load(layout=dot_layout_a)
            next_a_hi = (
                a_smem.index(buf).slice(half_k, half_k, 1).load(layout=dot_layout_a)
            )
            next_bg_lo = (
                bg_smem.index(buf)
                .slice(0, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            next_bg_hi = (
                bg_smem.index(buf)
                .slice(half_k, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            next_bu_lo = (
                bu_smem.index(buf)
                .slice(0, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            next_bu_hi = (
                bu_smem.index(buf)
                .slice(half_k, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )

        acc_g_lo = gl.amd.cdna5.wmma(a_lo, bg_lo, acc_g_lo)
        acc_g_hi = gl.amd.cdna5.wmma(a_hi, bg_hi, acc_g_hi)
        acc_u_lo = gl.amd.cdna5.wmma(a_lo, bu_lo, acc_u_lo)
        acc_u_hi = gl.amd.cdna5.wmma(a_hi, bu_hi, acc_u_hi)

        if tile + 1 < num_k_tiles:
            a_lo = next_a_lo
            a_hi = next_a_hi
            bg_lo = next_bg_lo
            bg_hi = next_bg_hi
            bu_lo = next_bu_lo
            bu_hi = next_bu_hi

    gate = (acc_g_lo + acc_g_hi).to(gl.bfloat16).to(gl.float32)
    up = (acc_u_lo + acc_u_hi).to(gl.bfloat16).to(gl.float32)
    gl.amd.cdna5.tdm.async_wait(0)
    silu_out = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(out_ptr.dtype.element_ty)

    offs_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma_layout))
    tile_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma_layout))
    mask = (off_m + offs_m)[:, None] < ACTUAL_M
    out_base = out_ptr + off_m.to(gl.int64) * stride_om
    output_offsets = (offs_m[:, None] * stride_om + tile_n[None, :] * stride_on).to(
        gl.int32
    )
    gl.amd.cdna5.buffer_store(silu_out, out_base, output_offsets, mask=mask)


def _gluon_wmma_dense_reduce_gfx1250_launch_metadata(grid, kernel, args):
    """Report the FP32 partial reduction and output store to Proton."""
    rows = grid[0]
    n = args["n"]
    split_k = args["SPLIT_K"]
    values = rows * n
    return {
        "name": kernel.name,
        "flops32": values * (split_k - 1),
        "bytes": values * split_k * args["partial_ptr"].element_size()
        + values * args["out_ptr"].element_size(),
    }


@gluon.jit(launch_metadata=_gluon_wmma_dense_reduce_gfx1250_launch_metadata)
def gluon_wmma_dense_reduce_gfx1250(
    partial_ptr,
    out_ptr,
    split_stride,
    row_stride,
    out_stride,
    n,
    SPLIT_K: gl.constexpr,
    BLOCK: gl.constexpr,
):
    """Sum split-K fp32 partials in split order and store one row tile in
    ``out_ptr``'s dtype."""
    row = gl.program_id(0)
    tile = gl.program_id(1)
    # 4 warps x 32 threads x 4 elements = 512 columns, one 16-byte buffer load.
    gl.static_assert(BLOCK == 512, "vectorized reduction tile is 512 columns")
    layout: gl.constexpr = gl.BlockedLayout([4], [32], [4], [0])
    offs = tile * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n
    acc = gl.zeros([BLOCK], gl.float32, layout)
    base = row * row_stride
    for split in range(0, SPLIT_K):
        acc += gl.amd.cdna5.buffer_load(
            partial_ptr + split * split_stride + base,
            offs.to(gl.int32),
            mask=mask,
            other=0.0,
        )
    gl.amd.cdna5.buffer_store(
        acc.to(out_ptr.dtype.element_ty),
        out_ptr + row * out_stride,
        offs.to(gl.int32),
        mask=mask,
    )


def _gluon_wmma_dense_reduce_fp8_gfx1250_launch_metadata(grid, kernel, args):
    """Report the FP32 partial reduction and the codes and scales it stores."""
    rows = grid[0]
    n = args["n"]
    split_k = args["SPLIT_K"]
    values = rows * n
    return {
        "name": kernel.name,
        "flops32": values * (split_k - 1),
        "bytes": values * split_k * args["partial_ptr"].element_size()
        + values
        + values // 32,
    }


@gluon.jit(launch_metadata=_gluon_wmma_dense_reduce_fp8_gfx1250_launch_metadata)
def gluon_wmma_dense_reduce_fp8_gfx1250(
    partial_ptr,
    codes_ptr,
    scales_ptr,
    split_stride,
    row_stride,
    n,
    SPLIT_K: gl.constexpr,
    BLOCK: gl.constexpr,
):
    """Sum split-K FP32 partials in split order, round to BF16, and store the
    row tile as group-32 E4M3 codes and UE8M0 scales.

    Rounded like ``gluon_quantize_fp8_group32_ue8m0_gfx1250`` reading the BF16
    result, so it matches the unfused reduction and quantization exactly. Each
    thread loads four contiguous partials; eight threads hold one group.
    """
    row = gl.program_id(0)
    tile = gl.program_id(1)
    gl.static_assert(BLOCK == 512, "vectorized reduction tile is 512 columns")
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    groups = tile * (BLOCK // 32) + gl.arange(
        0, BLOCK // 32, layout=gl.SliceLayout(1, layout)
    )
    lanes = gl.arange(0, 32, layout=gl.SliceLayout(0, layout))
    offs = groups[:, None] * 32 + lanes[None, :]
    mask = offs < n
    acc = gl.zeros([BLOCK // 32, 32], gl.float32, layout)
    base = row * row_stride
    for split in range(0, SPLIT_K):
        acc += gl.amd.cdna5.buffer_load(
            partial_ptr + split * split_stride + base,
            offs.to(gl.int32),
            mask=mask,
            other=0.0,
        )
    values = acc.to(gl.bfloat16).to(gl.float32)
    amax = gl.maximum(gl.max(gl.abs(values), axis=1), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    scale = (exponent << 23).to(gl.float32, bitcast=True)
    codes = gl.div_rn(values, scale[:, None]).to(gl.float8e4nv)
    gl.amd.cdna5.buffer_store(codes, codes_ptr + row * n, offs.to(gl.int32), mask=mask)
    gl.amd.cdna5.buffer_store(
        exponent.to(gl.uint8),
        scales_ptr + row * (n // 32),
        groups.to(gl.int32),
        mask=groups < n // 32,
    )


def _dense_split_k(
    n: int,
    block_n: int,
    k_tiles: int,
    num_buffers: int,
) -> int:
    """Return the largest split that divides the K tiles and fits on the CUs.

    Each split keeps at least eight K tiles, and at least one full buffer pipeline.
    """

    ctas = triton.cdiv(n, block_n)
    min_tiles = max(num_buffers, 8)
    for split in (8, 4, 2):
        if (
            k_tiles % split == 0
            and k_tiles // split >= min_tiles
            and ctas * split <= _NUM_CUS
        ):
            return split
    return 1


def _use_wide_split_tiles(n: int, k: int) -> bool:
    """Whether decode rows of an ``[n, k]`` weight take 64-column tiles split
    along K instead of one 16- or 32-column tile per CU.

    Narrow-N, long-K weights otherwise give each CU one or two waves
    streaming a long K panel, which leaves HBM latency exposed. Four waves
    per tile, with K split so the tiles times splits still cover at least a
    quarter of the CUs, measured on MI455X (8 rows, us): 4096 x 8192 8.06 ->
    6.97, 2048 x 8192 6.25 -> ~5.6, 1152 x 8192 5.84 -> ~4.7, 4608 x 8192
    8.15 -> 7.80. Wide-N weights (32-column tiles from 192 tiles) already
    fill the CUs and stay as they are. Below K = 8192 the split's partials
    and reduce cost more than the shorter panel saves: 4096 x 4096 1 / 8 rows
    5.27 / 5.58 against 4.72 / 5.36, 2048 x 7168 16 rows 6.90 against 6.40.
    """
    if (
        n % _WIDE_BLOCK_N
        or k < _WIDE_MIN_K
        or k % 256
        or (n % 32 == 0 and n // 32 >= 192)
    ):
        return False
    tiles = n // _WIDE_BLOCK_N
    split = _dense_split_k(n, _WIDE_BLOCK_N, k // 256, _WIDE_BUFFERS)
    return tiles * split >= _NUM_CUS // 4


@functools.cache
def dense_num_xcds_gfx1250(device: torch.device) -> int:
    """Return the XCDs, each with its own L2, of ``device``'s partition.

    Rounded, so a part with a few CUs disabled per XCD still counts them all.
    """
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, round(cus / _CUS_PER_XCD))


def _use_half_stages(block_m: int, block_n: int, block_k: int) -> bool:
    """Return whether 64 x 128 tiles stream their 256-wide K tiles in halves.

    LDS holds three whole stages of these tiles, so only two are in flight;
    six half stages keep five in flight. The result is bitwise the same.
    MI455X, cold weights, graph replay, Muse Spark projections (us, whole ->
    half stages): 4608 x 8192 at 224 and 256 rows 29.5 -> 21.7 and 29.6 ->
    21.9; 8192 x 4096 at 192 rows 14.7 -> 12.3; 8192 x 2048 at 192 rows 8.2
    -> 7.4. 64 x 64 tiles, which hold four whole stages, gained or lost up to
    0.9 us depending on the shape, so they keep whole stages.
    """
    return block_m == 64 and block_n == 128 and block_k == 256


def _dense_num_buffers(
    requested: int,
    k_tiles: int,
    ctas: int,
    *,
    block_m: int,
    block_n: int,
    block_k: int,
) -> int:
    """Return the TDM buffer count: the request, capped by K and by LDS.

    Decode streams B once, so the buffers ahead of the WMMAs set the bytes in
    flight. A grid past 256 CUs keeps two programs resident on a CU, which
    then split its 320 KB; deeper buffers beat a third resident program. The
    padded layout adds 8 elements per K row.
    """
    stage_bytes = (block_m + block_n) * (block_k + 8) * 2
    per_cta = _LDS_BYTES // min(triton.cdiv(ctas, _NUM_CUS), 2)
    return max(2, min(requested, k_tiles, per_cta // stage_bytes))


def _launch_wmma_tdm_dense_tiles(
    A: torch.Tensor,
    B: torch.Tensor,
    out: torch.Tensor,
    *,
    block_n: int,
    block_k: int,
    split_k: int | None,
    num_buffers: int,
    block_m: int,
    warp_bases: tuple[tuple[int, int], ...],
    counters: torch.Tensor | None,
    addends: tuple[torch.Tensor, torch.Tensor] | None = None,
    fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    silu_and_mul: bool = False,
    reduce_from_zero: bool = False,
    head_prologue: DenseHeadPrologue | None = None,
    head_prologue_separate: bool = False,
) -> None:
    """Launch one dense WMMA grid over every ``block_m``-row tile of ``A``.

    ``warp_bases`` places the warps on 16x16 WMMA tiles. ``addends`` fuses
    ``bf16(A @ B.T) + addends[0] + addends[1]`` and needs one K split.
    The result is stored in ``out``'s dtype.

    A ``[M, G, K]`` ``A`` with ``[G, N, K]`` ``B`` and contiguous
    ``[M, G, N]`` ``out`` runs the G group products in the same grid.
    ``fp8_out`` (codes ``[M, G * N]``, scales ``[M, G * N / 32]``) replaces
    ``out`` with the group-32 FP8 quantization of the BF16 result, written by
    the split-K reduction, so it needs more than one K split.

    ``counters`` (zeroed int32, at least
    :func:`gluon_wmma_tdm_dense_num_counters_gfx1250` of them) let the last
    K split of each tile reduce the partials in the GEMM launch and return
    the counters zeroed; ``None`` reduces them in a separate launch.
    """
    grouped = A.ndim == 3
    groups = A.shape[1] if grouped else 1
    m = A.shape[0]
    k_tiles = A.shape[-1] // block_k
    n = B.shape[-2]
    if split_k is None:
        split_k = (
            1
            if addends is not None
            else _dense_split_k(groups * n, block_n, k_tiles, num_buffers)
        )
    if k_tiles % split_k != 0:
        raise ValueError(f"split_k={split_k} must divide K/{block_k}={k_tiles}")
    if split_k > 1 and k_tiles // split_k < 2:
        raise ValueError(
            "each split needs at least two K tiles for a full TDM pipeline"
        )
    if split_k > 1 and addends is not None:
        raise ValueError("the add3 epilogue needs split_k=1")
    if fp8_out is not None and split_k == 1:
        raise ValueError("the FP8 output is quantized by the split-K reduction")
    stage_k = block_k // 2 if _use_half_stages(block_m, block_n, block_k) else block_k
    stages_per_tile = block_k // stage_k
    num_buffers = _dense_num_buffers(
        stages_per_tile * num_buffers,
        stages_per_tile * k_tiles // split_k,
        groups * triton.cdiv(n, block_n) * split_k * triton.cdiv(m, block_m),
        block_m=block_m,
        block_n=block_n,
        block_k=stage_k,
    )
    partial = (
        _alloc_split_k_partial(split_k, m, groups, n, A.device)
        if (split_k > 1 or silu_and_mul or head_prologue is not None)
        else out
    )
    if out is None:
        # Every program stores a partial; the FP8 reduction writes the result.
        out = partial
    if grouped:
        group_strides = (A.stride(1), B.stride(0), out.stride(-2))
        A, B = A[:, 0], B[0]
        tile_out = out if out is partial else out[:, 0]
    else:
        group_strides = (0, 0, 0)
        tile_out = out
    if addends is None:
        # None compiles the unused add3 operands out of the kernel arguments.
        addend_args = (None, None, None, None)
    else:
        addend_args = (*addends, addends[0].stride(0), addends[1].stride(0))
    grid = (groups * triton.cdiv(n, block_n), split_k, triton.cdiv(m, block_m))
    num_xcds = (
        dense_num_xcds_gfx1250(A.device) if block_m > _DISPATCH_ORDER_MAX_BLOCK_M else 1
    )
    fused_reduce = (
        split_k > 1
        and fp8_out is None
        and counters is not None
        and not silu_and_mul
        and head_prologue is None
    )
    if head_prologue is not None:
        if counters is None or grouped or head_prologue.head_dim % block_n != 0:
            raise ValueError(
                "head_prologue requires ungrouped counters and head_dim % block_n == 0"
            )
        _check_dense_counters(counters, head_prologue.num_heads * grid[2], A.device)
        prologue_args = head_prologue.kernel_args()
        reduce_from_zero = head_prologue_separate
    else:
        prologue_args = {}
    if silu_and_mul:
        if counters is None or grouped or (n // 2) % block_n != 0:
            raise ValueError(
                "silu_and_mul requires ungrouped counters and (N // 2) % block_n == 0"
            )
        _check_dense_counters(counters, (grid[0] // 2) * grid[2], A.device)
    elif fused_reduce:
        _check_dense_counters(counters, grid[0] * grid[2], A.device)
    _wmma_tdm_dense_kernel[grid](
        A,
        B,
        tile_out,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        tile_out.stride(0),
        tile_out.stride(-1),
        partial,
        partial.stride(0),
        partial.stride(1),
        (
            counters
            if (fused_reduce or silu_and_mul or head_prologue is not None)
            else None
        ),
        *addend_args,
        *group_strides,
        ACTUAL_M=m,
        N=n,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        STAGE_K=stage_k,
        NUM_BUFFERS=num_buffers,
        K=A.shape[1],
        SPLIT_K=split_k,
        WARP_BASES=warp_bases,
        EVEN_N=n % block_n == 0,
        ADD3=addends is not None,
        GROUPS=groups,
        FUSED_REDUCE=fused_reduce,
        NUM_XCDS=num_xcds,
        SILU_AND_MUL=silu_and_mul,
        REDUCE_FROM_ZERO=reduce_from_zero,
        **prologue_args,
        num_warps=1 << len(warp_bases),
        num_stages=1,
        waves_per_eu=1,
        **extern_compile_options(),
    )
    if fp8_out is not None:
        codes, scales = fp8_out
        gluon_wmma_dense_reduce_fp8_gfx1250[
            (m, triton.cdiv(groups * n, _REDUCE_BLOCK_N))
        ](
            partial,
            codes,
            scales,
            partial.stride(0),
            partial.stride(1),
            groups * n,
            SPLIT_K=split_k,
            BLOCK=_REDUCE_BLOCK_N,
            num_warps=4,
            num_stages=1,
        )
    elif (
        split_k > 1 and not fused_reduce and not silu_and_mul and head_prologue is None
    ):
        _reduce_dense_partials(partial, out.view(m, groups * n) if grouped else out)


def _check_dense_counters(
    counters: torch.Tensor, num_counters: int, device: torch.device
) -> None:
    if (
        counters.dtype != torch.int32
        or counters.device != device
        or not counters.is_contiguous()
        or counters.numel() < num_counters
    ):
        raise ValueError(
            f"the dense split-K reduction needs {num_counters} contiguous int32 "
            f"counters on {device}, got {counters.dtype} {tuple(counters.shape)} "
            f"on {counters.device}"
        )


def gluon_wmma_tdm_dense_num_counters_gfx1250(m: int, n: int) -> int:
    """Return how many split-K arrival counters a dense launch of ``m`` rows
    and ``n`` columns may need: one per output tile, bounded by the smallest
    (16 x 16) tile."""
    return triton.cdiv(m, 16) * triton.cdiv(n, 16)


def _reduce_dense_partials(partial: torch.Tensor, out: torch.Tensor) -> None:
    """Sum ``[split_k, M, N]`` FP32 partials into ``out``'s dtype."""
    split_k, m, n = partial.shape
    gluon_wmma_dense_reduce_gfx1250[(m, triton.cdiv(n, _REDUCE_BLOCK_N))](
        partial,
        out,
        partial.stride(0),
        partial.stride(1),
        out.stride(0),
        n,
        SPLIT_K=split_k,
        BLOCK=_REDUCE_BLOCK_N,
        num_warps=4,
        num_stages=1,
    )


def _use_dense_m64_tile(m: int) -> bool:
    return _DENSE_M64_MIN_M <= m <= _DENSE_MAX_M


def _dense_row_tile(m: int) -> int:
    """Row tile of ``gluon_wmma_tdm_dense_gfx1250`` for 17 to 64 rows.

    Through 32 rows a 32-row tile beats the 64-row one: A's share of each
    LDS stage halves, so the ring holds eight stages instead of six and more
    of B streams in flight. MI455X, cold weights, graph replay, 32 rows:
    4608 x 8192 11.4 -> 9.0 us, 8192 x 4096 7.8 -> 7.5, 6144 x 4096
    7.3 -> 6.3, 2560 x 8192 11.4 -> 10.2 (2048 x 8192 9.1 against 9.3).
    """
    return 32 if m <= _DENSE_ROW_TILE_32_MAX_M else 64


def use_gluon_wmma_dense_gfx1250(m: int, k: int, n: int) -> bool:
    """Return whether CDNA5 dense WMMA accepts this K3 projection shape.

    Up to 16 rows run as one 16-row tile. Past that, two 16-row tiles would
    each re-read all of B, so 17 to 64 rows run as one 32- or 64-row tile that
    streams B once; past that tile rocBLAS keeps the shape. Through 8192
    columns the 64-row tile gives each of the 256 CUs one 32-column block;
    wider outputs need a second round of blocks, so rocBLAS keeps those too.
    Preferring this over the M == 1 row-CTA GEMV is the registry's choice,
    not this predicate's.
    """
    if k % 128 != 0 or n <= 0 or n % 8 != 0:
        return False
    if _use_dense_m64_tile(m):
        return n <= _DENSE_M64_MAX_N
    return 1 <= m < _DENSE_M64_MIN_M


# A single row's columns split into 32-wide blocks, one program each. Once
# they cover three quarters of the CUs this beat the row-CTA GEMV on MI455X
# (graph replay, cold weights): 6144 x 4096 5.1 against 5.5 us, 8192 x 2048
# 3.8 against 4.9 us, 50512 x 8192 44 against 68 us; at 4608 x 8192 (144
# blocks) and narrower the row-CTA GEMV stayed ahead.
_SINGLE_ROW_MIN_N = 32 * _NUM_CUS * 3 // 4


def use_gluon_wmma_dense_single_row_gfx1250(n: int, k: int) -> bool:
    """Return whether one activation row of ``[N, K]`` should run here rather
    than through the row-CTA GEMV."""
    return n >= _SINGLE_ROW_MIN_N and use_gluon_wmma_dense_gfx1250(1, k, n)


def _check_projection_rows(m: int) -> None:
    if not 1 <= m <= _DENSE_MAX_M:
        raise ValueError(f"A must contain 1 to {_DENSE_MAX_M} rows, got {m}")


def gluon_wmma_tdm_dense_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    split_k: int | None,
    counters: torch.Tensor | None,
) -> torch.Tensor:
    """Compute a small-M dense BF16 projection on CDNA5.

    Args:
        A: Contiguous BF16 activations shaped ``[M, K]``.
        B: Contiguous BF16 weights shaped ``[N, K]`` on A's device.
        out: Optional BF16 destination with contiguous columns.
        split_k: One of 1, 2, 4, or 8 partitions, or ``None`` for CU-based selection.
        counters: Zeroed int32 split-K arrival counters, at least
            ``gluon_wmma_tdm_dense_num_counters_gfx1250(M, N)`` of them. The
            last K split of each tile then reduces the partials in the GEMM
            launch and leaves the counters zeroed, so launches ordered on one
            stream may share them. ``None`` reduces in a separate launch.

    Returns:
        The BF16 ``[M, N]`` projection, using ``out`` when supplied.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D")
    m, k = A.shape
    n = B.shape[0]
    if B.shape[1] != k:
        raise ValueError(f"B must be [N, {k}], got {tuple(B.shape)}")
    for name, tensor in (("A", A), ("B", B)):
        if (
            tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != A.device
        ):
            raise ValueError(f"{name} must be contiguous GPU BF16 colocated with A")
    if split_k not in (None, 1, 2, 4, 8):
        raise ValueError("split_k must be one of 1, 2, 4, or 8")
    if not use_gluon_wmma_dense_gfx1250(m, k, n):
        raise ValueError(
            f"dense WMMA needs 1 <= M <= {_DENSE_MAX_M}, K % 128 == 0, "
            f"N > 0, N % 8 == 0 and, from M={_DENSE_M64_MIN_M}, N <= "
            f"{_DENSE_M64_MAX_N}; got M={m}, K={k}, N={n}"
        )

    if out is None:
        out = A.new_empty((m, n))
    elif (
        tuple(out.shape) != (m, n)
        or out.dtype != torch.bfloat16
        or not out.is_cuda
        or out.device != A.device
        or out.stride(-1) != 1
        or out.stride(0) < n
    ):
        raise ValueError(
            f"out must be GPU BF16 ({m}, {n}) with unit row stride colocated with A"
        )

    block_m, block_n, block_k, num_buffers, warp_bases, tile_split_k = (
        _wmma_dense_tiles(m, n, k, split_k)
    )
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        counters=counters,
        split_k=tile_split_k,
        num_buffers=num_buffers,
    )
    return out


def _wmma_dense_tiles(
    m: int, n: int, k: int, split_k: int | None
) -> tuple[int, int, int, int, tuple[tuple[int, int], ...], int | None]:
    """Return dense WMMA tiles for ``gluon_wmma_tdm_dense_gfx1250``."""
    block_k = 256 if k % 256 == 0 else 128
    if _use_dense_m64_tile(m):
        return (
            _dense_row_tile(m),
            32,
            block_k,
            _DENSE_BUFFERS,
            _WARP_BASES_4,
            split_k,
        )
    if _use_128_column_tiles(16, n):
        return (16, 128, 128, 6, _WARP_BASES_N8, split_k)
    if split_k is None and _use_wide_split_tiles(n, k):
        return (16, _WIDE_BLOCK_N, 256, _WIDE_BUFFERS, _WARP_BASES_N4, None)
    # One warp per 16-column WMMA tile along N.
    block_n = 32 if n % 32 == 0 and n // 32 >= 192 else 16
    return (
        16,
        block_n,
        block_k,
        _DENSE_BUFFERS,
        _WARP_BASES_2 if block_n == 32 else _WARP_BASES_1,
        split_k,
    )


def gluon_wmma_tdm_mla_qkv_gate_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
) -> torch.Tensor:
    """Run the CDNA5 MLA QKV/gate projection candidate."""
    _check_projection_rows(A.shape[0])
    for name, tensor, shape in (
        ("A", A, (A.shape[0], 7168)),
        ("B", B, (3648, 7168)),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != A.device
        ):
            raise ValueError(
                f"{name} must be contiguous GPU BF16 {shape} colocated with A"
            )

    out = A.new_empty((A.shape[0], 3648))
    if _use_dense_m64_tile(A.shape[0]):
        _launch_wmma_tdm_dense_tiles(
            A,
            B,
            out,
            block_m=64,
            block_n=32,
            block_k=256,
            warp_bases=_WARP_BASES_4,
            counters=None,
            split_k=1,
            num_buffers=_DENSE_BUFFERS,
        )
        return out
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=16,
        block_n=16,
        block_k=256,
        warp_bases=_WARP_BASES_1,
        counters=None,
        split_k=None,
        num_buffers=_DENSE_BUFFERS,
    )
    return out


def gluon_wmma_tdm_kda_qkvfab_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the CDNA5 KDA QKVFAB projection candidate."""
    _check_projection_rows(A.shape[0])
    for name, tensor, shape in (
        ("A", A, (A.shape[0], 7168)),
        ("B", B, (6288, 7168)),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != A.device
        ):
            raise ValueError(
                f"{name} must be contiguous GPU BF16 {shape} colocated with A"
            )

    if out is None:
        out = A.new_empty((A.shape[0], 6288))
    elif (
        tuple(out.shape) != (A.shape[0], 6288)
        or out.dtype != torch.bfloat16
        or not out.is_cuda
        or not out.is_contiguous()
        or out.device != A.device
    ):
        raise ValueError(
            f"out must be contiguous GPU BF16 ({A.shape[0]}, 6288) " "colocated with A"
        )
    if _use_dense_m64_tile(A.shape[0]):
        # 6288 columns leave a 16-column tail in the last 32-column tile.
        _launch_wmma_tdm_dense_tiles(
            A,
            B,
            out,
            block_m=64,
            block_n=32,
            block_k=256,
            warp_bases=_WARP_BASES_4,
            counters=None,
            split_k=1,
            num_buffers=_DENSE_BUFFERS,
        )
        return out
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=16,
        block_n=16,
        block_k=256,
        warp_bases=_WARP_BASES_1,
        counters=None,
        split_k=None,
        num_buffers=_DENSE_BUFFERS,
    )
    return out


@gluon.jit
def _wmma_tdm_add3_m16_kernel(
    a_ptr,
    b_ptr,
    addend_a_ptr,
    addend_b_ptr,
    out_ptr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_addend_am,
    stride_addend_an,
    stride_addend_bm,
    stride_addend_bn,
    stride_om,
    stride_on,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
):
    """Fixed-shape CDNA5 TDM/LDS/WMMA projection-plus-add3 kernel."""
    M: gl.constexpr = 16
    K: gl.constexpr = 3584
    pid_n = gl.program_id(0)

    gl.static_assert(
        BLOCK_N == 16 or BLOCK_N == 32,
        "candidate supports one or two WMMA output tiles",
    )
    gl.static_assert(
        BLOCK_K == 128 or BLOCK_K == 256, "candidate uses 128- or 256-wide K tiles"
    )
    gl.static_assert(
        K % BLOCK_K == 0 and K // BLOCK_K >= NUM_BUFFERS - 1 and NUM_BUFFERS >= 2,
        "the TDM prologue must fit inside K",
    )

    # One warp per 16-column WMMA tile, laid out along N.
    warp_bases: gl.constexpr = [] if BLOCK_N == 16 else [[0, 1]]
    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=warp_bases,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    shared_layout_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[256, 8]], [M, BLOCK_K], [1, 0]
    )
    shared_layout_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[256, 8]], [BLOCK_N, BLOCK_K], [1, 0]
    )

    a_smem = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty,
        [NUM_BUFFERS, M, BLOCK_K],
        shared_layout_a,
    )
    b_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_N, BLOCK_K],
        shared_layout_b,
    )
    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr,
        shape=(M, K),
        strides=(stride_am, stride_ak),
        block_shape=(M, BLOCK_K),
        layout=shared_layout_a,
    )
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + pid_n * BLOCK_N * stride_bn,
        shape=(BLOCK_N, K),
        strides=(stride_bn, stride_bk),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=shared_layout_b,
    )

    # NUM_BUFFERS - 1 tiles are prefetched before the issue/wait/WMMA loop.
    for tile in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.cdna5.tdm.async_load(a_desc, [0, tile * BLOCK_K], a_smem.index(tile))
        gl.amd.cdna5.tdm.async_load(b_desc, [0, tile * BLOCK_K], b_smem.index(tile))

    acc = gl.zeros((M, BLOCK_N), gl.float32, wmma_layout)
    num_k_tiles: gl.constexpr = K // BLOCK_K
    gl.amd.cdna5.tdm.async_wait(2 * (NUM_BUFFERS - 2))
    for tile in gl.static_range(num_k_tiles):
        with gl.amd.warp_pipeline_stage("tdm+lds", priority=1):
            a = a_smem.index(tile % NUM_BUFFERS).load(layout=dot_layout_a)
            b = (
                b_smem.index(tile % NUM_BUFFERS)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            gl.amd.cdna5.tdm.async_load(
                a_desc,
                [0, (tile + NUM_BUFFERS - 1) * BLOCK_K],
                a_smem.index((tile + NUM_BUFFERS - 1) % NUM_BUFFERS),
                pred=tile + NUM_BUFFERS - 1 < num_k_tiles,
            )
            gl.amd.cdna5.tdm.async_load(
                b_desc,
                [0, (tile + NUM_BUFFERS - 1) * BLOCK_K],
                b_smem.index((tile + NUM_BUFFERS - 1) % NUM_BUFFERS),
                pred=tile + NUM_BUFFERS - 1 < num_k_tiles,
            )
        # Keep up to NUM_BUFFERS - 2 A/B batches in flight while consuming the oldest.
        gl.amd.cdna5.tdm.async_wait(2 * (NUM_BUFFERS - 2))
        with gl.amd.warp_pipeline_stage("wmma", priority=0):
            acc = gl.amd.cdna5.wmma(a, b, acc)
    gl.amd.cdna5.tdm.async_wait(0)

    offs_m = gl.arange(0, M, gl.SliceLayout(1, wmma_layout))
    offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma_layout))
    tile_n = pid_n * BLOCK_N + offs_n
    addend_a_offsets = (
        offs_m[:, None] * stride_addend_am + tile_n[None, :] * stride_addend_an
    ).to(gl.int32)
    addend_b_offsets = (
        offs_m[:, None] * stride_addend_bm + tile_n[None, :] * stride_addend_bn
    ).to(gl.int32)
    output_offsets = (offs_m[:, None] * stride_om + tile_n[None, :] * stride_on).to(
        gl.int32
    )

    # Preserve the materialized BF16 projection boundary used by torch.mm.
    projected = acc.to(gl.bfloat16)
    addend_a = gl.amd.cdna5.buffer_load(addend_a_ptr, addend_a_offsets)
    addend_b = gl.amd.cdna5.buffer_load(addend_b_ptr, addend_b_offsets)
    gl.amd.cdna5.buffer_store(
        (projected + addend_a + addend_b).to(gl.bfloat16),
        out_ptr,
        output_offsets,
    )


def gluon_wmma_tdm_add3_m16_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    addend_a: torch.Tensor,
    addend_b: torch.Tensor,
) -> torch.Tensor:
    """Run the Kimi-K3 M=16 CDNA5 TDM/LDS/WMMA projection-plus-add3 path."""
    for name, tensor, shape in (
        ("A", A, (16, 3584)),
        ("B", B, (7168, 3584)),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != A.device
        ):
            raise ValueError(
                f"{name} must be contiguous GPU BF16 {shape} colocated with A"
            )
    for name, tensor in (("addend_a", addend_a), ("addend_b", addend_b)):
        if (
            tuple(tensor.shape) != (16, 7168)
            or tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or tensor.device != A.device
            or tensor.stride(1) != 1
        ):
            raise ValueError(
                f"{name} must be GPU BF16 (16, 7168) with unit inner stride "
                "colocated with A"
            )

    out = A.new_empty((16, 7168))
    block_n, block_k, num_buffers = 32, 256, 6
    _wmma_tdm_add3_m16_kernel[(7168 // block_n,)](
        A,
        B,
        addend_a,
        addend_b,
        out,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        addend_a.stride(0),
        addend_a.stride(1),
        addend_b.stride(0),
        addend_b.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        NUM_BUFFERS=num_buffers,
        num_warps=block_n // 16,
        num_stages=1,
        waves_per_eu=1,
    )
    return out


def gluon_wmma_tdm_add3_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    addend_a: torch.Tensor,
    addend_b: torch.Tensor,
) -> torch.Tensor:
    """Run the Kimi-K3 CDNA5 projection-plus-add3 path on up to 64 rows.

    Up to 16 rows run as one 16-row tile and 17 to 64 rows as one 64-row tile.
    The sum keeps the M16 kernel's rounding: the projection is materialized in
    BF16 before each BF16 addition.
    """
    m = A.shape[0] if A.ndim == 2 else 0
    if not 1 <= m <= _DENSE_MAX_M:
        raise ValueError(f"A must hold 1 to {_DENSE_MAX_M} rows, got {tuple(A.shape)}")
    for name, tensor, shape in (
        ("A", A, (m, 3584)),
        ("B", B, (7168, 3584)),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != A.device
        ):
            raise ValueError(
                f"{name} must be contiguous GPU BF16 {shape} colocated with A"
            )
    for name, tensor in (("addend_a", addend_a), ("addend_b", addend_b)):
        if (
            tuple(tensor.shape) != (m, 7168)
            or tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or tensor.device != A.device
            or tensor.stride(1) != 1
        ):
            raise ValueError(
                f"{name} must be GPU BF16 ({m}, 7168) with unit inner stride "
                "colocated with A"
            )

    out = A.new_empty((m, 7168))
    if _use_dense_m64_tile(m):
        block_m, warp_bases = 64, _WARP_BASES_4
    else:
        block_m, warp_bases = 16, _WARP_BASES_2
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=block_m,
        block_n=32,
        block_k=256,
        warp_bases=warp_bases,
        counters=None,
        split_k=1,
        num_buffers=_DENSE_BUFFERS,
        addends=(addend_a, addend_b),
    )
    return out


@triton.jit
def _mm_a16w16_add3_m16_kernel(
    A,
    B,
    AddendA,
    AddendB,
    Out,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_aam: tl.constexpr,
    stride_aan: tl.constexpr,
    stride_abm: tl.constexpr,
    stride_abn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BF16_BOUNDARY: tl.constexpr,
):
    """Wave32 WMMA projection with a BF16-boundary add3 epilogue."""

    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, 16)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    output_mask = offs_n[None, :] < N
    if BF16_BOUNDARY:
        # Match torch.mm's materialized BF16 output before the add3 operation.
        projected = acc.to(tl.bfloat16)
    else:
        # Match gfx950's fused MFMA epilogue: add in FP32, cast at store.
        projected = acc
    add_a = tl.load(
        AddendA + offs_m[:, None] * stride_aam + offs_n[None, :] * stride_aan,
        mask=output_mask,
    )
    add_b = tl.load(
        AddendB + offs_m[:, None] * stride_abm + offs_n[None, :] * stride_abn,
        mask=output_mask,
    )
    tl.store(
        Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        projected + add_a + add_b,
        mask=output_mask,
    )


def triton_mm_a16w16_add3_m16_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    addend_a: torch.Tensor,
    addend_b: torch.Tensor,
    *,
    block_n: int = 32,
    block_k: int = 32,
    num_warps: int = 2,
    num_stages: int = 1,
    waves_per_eu: int = 1,
    bf16_boundary: bool = True,
) -> torch.Tensor:
    """Compute the Kimi K3 M16 projection-plus-add3 with wave32 WMMA."""

    if A.shape != (16, 3584) or B.shape != (7168, 3584):
        raise ValueError(
            "gfx1250 add3 requires A [16,3584] and B [7168,3584], "
            f"got {tuple(A.shape)} and {tuple(B.shape)}"
        )
    for name, tensor, expected_shape in (
        ("addend_a", addend_a, (16, 7168)),
        ("addend_b", addend_b, (16, 7168)),
    ):
        if tensor.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}")
    for name, tensor in (("B", B), ("addend_a", addend_a), ("addend_b", addend_b)):
        if tensor.device != A.device or tensor.dtype != A.dtype:
            raise ValueError(f"{name} must be colocated with A and have A's dtype")
    if A.dtype != torch.bfloat16 or not A.is_cuda or not A.is_contiguous():
        raise ValueError("A must be a contiguous GPU BF16 tensor")
    if not B.is_contiguous():
        raise ValueError("B must be contiguous")
    if addend_a.stride(1) != 1 or addend_b.stride(1) != 1:
        raise ValueError("addends must have unit inner stride")
    if block_n not in (16, 32, 64, 128) or block_k not in (
        16,
        32,
        64,
        128,
        256,
    ):
        raise ValueError("unsupported add3 output or K tile")
    if num_stages not in (1, 2, 3, 4):
        raise ValueError("num_stages must be between 1 and 4")

    out = torch.empty_like(addend_a)
    _mm_a16w16_add3_m16_kernel[(triton.cdiv(B.shape[0], block_n),)](
        A,
        B,
        addend_a,
        addend_b,
        out,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        addend_a.stride(0),
        addend_a.stride(1),
        addend_b.stride(0),
        addend_b.stride(1),
        out.stride(0),
        out.stride(1),
        N=B.shape[0],
        K=A.shape[1],
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BF16_BOUNDARY=bf16_boundary,
        num_warps=num_warps,
        num_stages=num_stages,
        waves_per_eu=waves_per_eu,
        matrix_instr_nonkdim=16,
    )
    return out


@gluon.jit
def _largem_swizzle2d(pid, grid_m, grid_n, GROUP_M: gl.constexpr):
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = gl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    gl.assume(group_size >= 0)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size
    return pid_m, pid_n


@gluon.jit
def _wmma_tdm_dense_largem_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_om,
    stride_on,
    M,
    N,
    K,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GROUP_M: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    WARP_BASES: gl.constexpr,
):
    """Dense BF16 CDNA5 TDM/WMMA GEMM for large K3 projections.

    M and N need not be multiples of the block shape. The TDM descriptors are
    bounded by the M and N passed in, so a trailing partial tile loads only
    the rows that exist, and the output store is masked against the same
    bounds, so whatever fills the rest of the tile cannot reach memory.
    """
    gl.static_assert(BLOCK_K == 128, "large-M path is tuned for 128-wide K tiles")
    gl.static_assert(NUM_BUFFERS == 2, "large-M path uses a double-buffer TDM pipeline")

    pid = gl.program_id(0)
    grid_m = gl.cdiv(M, BLOCK_M)
    grid_n = gl.cdiv(N, BLOCK_N)
    pid_m, pid_n = _largem_swizzle2d(pid, grid_m, grid_n, GROUP_M)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N

    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=WARP_BASES,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    shared_layout_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [BLOCK_M, BLOCK_K], [1, 0]
    )
    shared_layout_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [BLOCK_N, BLOCK_K], [1, 0]
    )

    a_smem = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_M, BLOCK_K],
        shared_layout_a,
    )
    b_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_N, BLOCK_K],
        shared_layout_b,
    )
    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr + off_m * stride_am,
        shape=(M - off_m, K),
        strides=(stride_am, stride_ak),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=shared_layout_a,
    )
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + off_n * stride_bn,
        shape=(N - off_n, K),
        strides=(stride_bn, stride_bk),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=shared_layout_b,
    )

    gl.amd.cdna5.tdm.async_load(a_desc, [0, 0], a_smem.index(0))
    gl.amd.cdna5.tdm.async_load(b_desc, [0, 0], b_smem.index(0))

    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    num_k_tiles = gl.cdiv(K, BLOCK_K)
    gl.assume(num_k_tiles > 0)
    for i in range(0, num_k_tiles - 1):
        next_idx = i + 1
        gl.amd.cdna5.tdm.async_load(
            a_desc,
            [0, next_idx * BLOCK_K],
            a_smem.index(next_idx % NUM_BUFFERS),
        )
        gl.amd.cdna5.tdm.async_load(
            b_desc,
            [0, next_idx * BLOCK_K],
            b_smem.index(next_idx % NUM_BUFFERS),
        )
        gl.amd.cdna5.tdm.async_wait(2)
        a = a_smem.index(i % NUM_BUFFERS).load(layout=dot_layout_a)
        b = b_smem.index(i % NUM_BUFFERS).permute([1, 0]).load(layout=dot_layout_b)
        acc = gl.amd.cdna5.wmma(a, b, acc)

    gl.amd.cdna5.tdm.async_wait(0)
    last_idx = num_k_tiles - 1
    a = a_smem.index(last_idx % NUM_BUFFERS).load(layout=dot_layout_a)
    b = b_smem.index(last_idx % NUM_BUFFERS).permute([1, 0]).load(layout=dot_layout_b)
    acc = gl.amd.cdna5.wmma(a, b, acc)

    offs_m = off_m + gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma_layout))
    offs_n = off_n + gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma_layout))
    output_offsets = (offs_m[:, None] * stride_om + offs_n[None, :] * stride_on).to(
        gl.int32
    )
    gl.amd.cdna5.buffer_store(
        acc.to(out_ptr.dtype.element_ty),
        out_ptr,
        output_offsets,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def _wmma_tdm_dense_largem_warp_pipeline_launch_metadata(grid, kernel, args):
    """Report useful FLOPs and the issued A/B tile reads plus the BF16 store."""
    m, n, k = args["M"], args["N"], args["K"]
    block_m, block_n = 256 * args["CTA_M"], 256 * args["CTA_N"]
    elem = args["a_ptr"].element_size()
    grid_m = triton.cdiv(m, block_m)
    grid_n = triton.cdiv(n, block_n)
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}]",
        "flops16": 2 * m * n * k,
        # Every cluster streams its A row panel and B column panel once; the
        # multicast hands each to all of the cluster's CTAs.
        "bytes": (grid_n * m + grid_m * n) * k * elem + m * n * elem,
    }


@gluon.jit
def _largem_warp_pipeline_xcd_tile(
    pid, grid_m, grid_n, NUM_XCDS: gl.constexpr, GROUP_M: gl.constexpr
):
    # Workgroups are dispatched round-robin over the XCDs. Give each XCD a
    # contiguous run of tile ids, then group GROUP_M row tiles per column
    # sweep, so tiles that share A rows or B columns run on the same L2.
    num_tiles = grid_m * grid_n
    xcd = pid % NUM_XCDS
    tile = (
        xcd * (num_tiles // NUM_XCDS)
        + gl.minimum(xcd, num_tiles % NUM_XCDS)
        + pid // NUM_XCDS
    )
    width = GROUP_M * grid_n
    first_m = (tile // width) * GROUP_M
    group_size = gl.minimum(grid_m - first_m, GROUP_M)
    pid_m = first_m + (tile % width) % group_size
    pid_n = (tile % width) // group_size
    return pid_m, pid_n


@gluon.jit
def _largem_warp_pipeline_consume(
    a_smem,
    b_smem,
    slot,
    refill_slot,
    a_desc,
    b_desc,
    acc,
    DOT_A: gl.constexpr,
    DOT_B: gl.constexpr,
    BLOCK_K: gl.constexpr,
    REFILL: gl.constexpr,
    CLUSTER: gl.constexpr,
):
    # One K tile in two half-K steps. The two waves sharing a SIMD alternate
    # between stage0 (TDM issue + LDS reads) and stage1 (WMMA), so one wave's
    # LDS reads overlap the other wave's matrix work.
    HALF_K: gl.constexpr = BLOCK_K // 2
    gl.amd.cdna5.tdm.async_wait(0)
    with gl.amd.warp_pipeline_stage("stage0"):
        if REFILL:
            # Waves 0-3 (one per SIMD) issue the refill of the other slot.
            gl.amd.cdna5.tdm.async_load(
                a_desc, [0, 0], a_smem.index(refill_slot), warp_used_hint=0b1111
            )
            gl.amd.cdna5.tdm.async_load(
                b_desc, [0, 0], b_smem.index(refill_slot), warp_used_hint=0b1111
            )
        a = a_smem.index(slot).slice(0, HALF_K, 1).load(layout=DOT_A)
        b = b_smem.index(slot).slice(0, HALF_K, 1).permute([1, 0]).load(layout=DOT_B)
    with gl.amd.warp_pipeline_stage("stage1"):
        acc = gl.amd.cdna5.wmma(a, b, acc)
    with gl.amd.warp_pipeline_stage("stage0"):
        a = a_smem.index(slot).slice(HALF_K, HALF_K, 1).load(layout=DOT_A)
        b = (
            b_smem.index(slot)
            .slice(HALF_K, HALF_K, 1)
            .permute([1, 0])
            .load(layout=DOT_B)
        )
        if REFILL:
            a_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
            b_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )
        if CLUSTER:
            # Keep the cluster's CTAs within one K tile of each other so
            # each multicast refill finds every destination slot free.
            gl.amd.cdna5.cluster.arrive()
    with gl.amd.warp_pipeline_stage("stage1"):
        acc = gl.amd.cdna5.wmma(a, b, acc)
        if CLUSTER:
            gl.amd.cdna5.cluster.wait()
    return a_desc, b_desc, acc


@gluon.constexpr_function
def _largem_warp_pipeline_layouts(cta_m, cta_n, block_k, num_warps):
    """LDS and WMMA layouts for a ``cta_m x cta_n`` cluster of 256 x 256 tiles.

    The layouts span the whole cluster tile, and their CGA part places each
    CTA's 256 x 256 slice, so one TDM load multicasts an A row panel to the
    CTAs of a cluster row and a B column panel to those of a cluster column.
    """
    tile = 256
    block_m, block_n = cta_m * tile, cta_n * tile
    # CTA-id bits walk M first, then N; the same bases as
    # make_cga_layout([cta_m, cta_n], [cta_m, cta_n], [0, 1]).
    cga = [[1 << i, 0] for i in range(cta_m.bit_length() - 1)] + [
        [0, 1 << i] for i in range(cta_n.bit_length() - 1)
    ]
    padded_a = gl.PaddedSharedLayout.with_identity_for(
        [[block_k, 8]], [block_m, block_k], [1, 0]
    )
    padded_b = gl.PaddedSharedLayout.with_identity_for(
        [[block_k, 8]], [block_n, block_k], [1, 0]
    )
    # Splitting the A rows and B columns across the two LDS partitions lets
    # paired waves read different partitions in the same instruction.
    _, _, local = gl.amd.cdna5.make_partitioned_dot_layouts(
        block_m,
        block_n,
        padded_a,
        padded_b,
        num_warps,
        [16, 16, 32],
        a_transposed=False,
        b_transposed=True,
        slice_m=tile,
        slice_n=tile,
        transposed=True,
    )
    wmma_layout = gl.amd.AMDWMMALayout(
        3, local.transposed, local.warp_bases, local.reg_bases, local.instr_shape, cga
    )
    cga_a = gl.DotOperandLayout(0, wmma_layout, 8).cga_layout
    # B sits in LDS as [N, K], so its CGA bases swap the operand's (K, N).
    cga_b = [[x[1], x[0]] for x in gl.DotOperandLayout(1, wmma_layout, 8).cga_layout]
    shared_a, shared_b, _ = gl.amd.cdna5.make_partitioned_dot_layouts(
        tile,
        tile,
        gl.PaddedSharedLayout.with_identity_for(
            [[block_k, 8]], [block_m, block_k], [1, 0], cga_a
        ),
        gl.PaddedSharedLayout.with_identity_for(
            [[block_k, 8]], [block_n, block_k], [1, 0], cga_b
        ),
        num_warps,
        [16, 16, 32],
        a_transposed=False,
        b_transposed=True,
        slice_m=tile,
        slice_n=tile,
        transposed=True,
    )
    shared_out = gl.PaddedSharedLayout.with_identity_for(
        [[tile, 8]], [block_m, block_n], [1, 0], cga
    )
    return shared_a, shared_b, shared_out, wmma_layout


# The live row count varies with the prefill chunk, so it must not split the
# compile cache on its divisibility.
@gluon.jit(
    launch_metadata=_wmma_tdm_dense_largem_warp_pipeline_launch_metadata,
    do_not_specialize=["M"],
)
def _wmma_tdm_dense_largem_warp_pipeline_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    stride_am,
    stride_bn,
    stride_om,
    M,
    N,
    K,
    CTA_M: gl.constexpr,
    CTA_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GROUP_M: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Eight-wave warp pipeline BF16 CDNA5 GEMM for wide large-M projections.

    Computes ``out = A @ B.T`` for unit-inner-stride A ``[M, K]``, B ``[N, K]``
    and out ``[M, N]``; K must be a multiple of BLOCK_K. Each program is a
    ``CTA_M x CTA_N`` cluster of CTAs, one 256 x 256 output tile each, that
    share A and B panels through TDM multicast. Ragged M and N edges are
    handled by bounding the TDM descriptors at the real M and N, which
    zero-fills the loads past the edge and clips the TDM store; CTAs wholly
    past the edge still run the loop, so every cluster barrier completes.
    """
    gl.static_assert(gl.num_warps() == 8, "the warp pipeline needs two waves per SIMD")
    gl.static_assert(gl.num_ctas() == CTA_M * CTA_N, "one CTA per cluster tile")
    BLOCK_M: gl.constexpr = CTA_M * 256
    BLOCK_N: gl.constexpr = CTA_N * 256
    CLUSTER: gl.constexpr = CTA_M * CTA_N > 1
    # Built here rather than passed in: layout objects are not valid launch
    # arguments for the JIT hooks (compile monitor) that serialize them.
    layouts: gl.constexpr = _largem_warp_pipeline_layouts(CTA_M, CTA_N, BLOCK_K, 8)
    SHARED_A: gl.constexpr = layouts[0]
    SHARED_B: gl.constexpr = layouts[1]
    SHARED_OUT: gl.constexpr = layouts[2]
    WMMA_LAYOUT: gl.constexpr = layouts[3]
    pid_m, pid_n = _largem_warp_pipeline_xcd_tile(
        gl.program_id(0),
        gl.cdiv(M, BLOCK_M),
        gl.cdiv(N, BLOCK_N),
        NUM_XCDS,
        GROUP_M,
    )
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    dot_a: gl.constexpr = gl.DotOperandLayout(0, WMMA_LAYOUT, 8)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, WMMA_LAYOUT, 8)

    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr + off_m * stride_am,
        shape=(M - off_m, K),
        strides=(stride_am, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=SHARED_A,
    )
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + off_n * stride_bn,
        shape=(N - off_n, K),
        strides=(stride_bn, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=SHARED_B,
    )
    a_smem = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [2, BLOCK_M, BLOCK_K], SHARED_A
    )
    b_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [2, BLOCK_N, BLOCK_K], SHARED_B
    )

    gl.amd.cdna5.tdm.async_load(a_desc, [0, 0], a_smem.index(0), warp_used_hint=0b1111)
    gl.amd.cdna5.tdm.async_load(b_desc, [0, 0], b_smem.index(0), warp_used_hint=0b1111)
    a_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(a_desc, add_offsets=[0, BLOCK_K])
    b_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(b_desc, add_offsets=[0, BLOCK_K])
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, WMMA_LAYOUT)
    num_k_tiles = gl.cdiv(K, BLOCK_K)
    gl.assume(num_k_tiles > 0)
    # Double buffer: consuming K tile i refills the other slot with tile i + 1.
    for i in range(0, num_k_tiles - 1):
        a_desc, b_desc, acc = _largem_warp_pipeline_consume(
            a_smem,
            b_smem,
            i % 2,
            (i + 1) % 2,
            a_desc,
            b_desc,
            acc,
            dot_a,
            dot_b,
            BLOCK_K,
            True,
            CLUSTER,
        )
    a_desc, b_desc, acc = _largem_warp_pipeline_consume(
        a_smem,
        b_smem,
        (num_k_tiles - 1) % 2,
        0,
        a_desc,
        b_desc,
        acc,
        dot_a,
        dot_b,
        BLOCK_K,
        False,
        CLUSTER,
    )

    # The operand buffers are dead here, so the output staging tile reuses
    # their LDS; one TDM store then writes the clipped tile.
    out_smem = gl.allocate_shared_memory(
        out_ptr.dtype.element_ty, [BLOCK_M, BLOCK_N], SHARED_OUT
    )
    out_smem.store(acc.to(out_ptr.dtype.element_ty))
    out_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=out_ptr + off_m * stride_om + off_n,
        shape=(M - off_m, N - off_n),
        strides=(stride_om, 1),
        block_shape=(BLOCK_M, BLOCK_N),
        layout=SHARED_OUT,
    )
    gl.amd.cdna5.tdm.async_store(out_desc, [0, 0], out_smem)
    gl.amd.cdna5.tdm.async_wait(0)


def gluon_mm_a16w16_largem_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run K3 BF16 projections on one CDNA5 WMMA kernel launch.

    From ``_LARGEM_WIDE_M`` rows this is the eight-wave warp pipeline kernel with
    256 x 256 tiles; fewer rows use the four-warp 128 x 128 kernel. Either
    covers the whole output, including ragged M and N edges, rather than
    having the caller peel them off into vendor calls.
    """

    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1]:
        raise ValueError("gfx1250 large-M projection expects A [M,K], B [N,K]")
    m, k = map(int, A.shape)
    n = int(B.shape[0])
    if not use_gluon_largem_gfx1250(m, k, n):
        raise ValueError(
            f"gfx1250 large-M projection requires M >= {_LARGEM_MIN_M} "
            f"and a K3 shape, got M={m} N={n} K={k}"
        )
    if (
        A.dtype != torch.bfloat16
        or B.dtype != torch.bfloat16
        or not A.is_cuda
        or A.device != B.device
        or not A.is_contiguous()
        or not B.is_contiguous()
    ):
        raise ValueError(
            "gfx1250 large-M projection requires contiguous GPU BF16 inputs"
        )
    if k % 128 != 0:
        raise ValueError(
            f"gfx1250 large-M projection requires K divisible by 128, got K={k}"
        )

    if out is None:
        out = A.new_empty((m, n))
    elif (
        out.shape != (m, n)
        or out.dtype != A.dtype
        or out.device != A.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "gfx1250 large-M output must be contiguous BF16 with shape "
            f"{(m, n)} on {A.device}"
        )
    _launch_largem(A, B, out)
    return out


def _launch_largem(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    """Store ``A @ B.T`` in ``out``'s dtype with the large-M kernels."""
    m, k = A.shape
    n = B.shape[0]
    # The warp pipeline kernel writes its tile with one TDM store, so it needs a
    # contiguous output; narrower outputs leave its 256-wide grid underfilled.
    if m >= _LARGEM_WIDE_M and n >= _LARGEM_WARP_PIPELINE_MIN_N and out.is_contiguous():
        cta_m, cta_n = _LARGEM_WARP_PIPELINE_CLUSTER
        grid = triton.cdiv(m, 256 * cta_m) * triton.cdiv(n, 256 * cta_n)
        _wmma_tdm_dense_largem_warp_pipeline_kernel[(grid,)](
            A,
            B,
            out,
            A.stride(0),
            B.stride(0),
            out.stride(0),
            m,
            n,
            k,
            CTA_M=cta_m,
            CTA_N=cta_n,
            BLOCK_K=_LARGEM_BLOCK_K,
            GROUP_M=_LARGEM_WARP_PIPELINE_GROUP_M,
            NUM_XCDS=_LARGEM_NUM_XCDS,
            num_warps=8,
            waves_per_eu=2,
            num_ctas=cta_m * cta_n,
        )
        return

    if m >= _LARGEM_WIDE_M and n >= _LARGEM_WIDE_N:
        block_m, block_n = 256, 256
        warp_bases, num_warps = _WARP_BASES_8, 8
        # A 256-wide tile already spans enough columns that grouping rows
        # for L2 reuse costs more than it returns.
        group_m = 1
    else:
        block_m = 128 if m < _LARGEM_BLOCK_M_CROSSOVER else 256
        # Only the block shape has to divide evenly here. Ragged M and N edges
        # are handled inside the kernel: its TDM descriptors are bounded by the
        # real M and N, so the trailing partial tiles load only the rows that
        # exist, and its stores are masked against the same bounds.
        block_n = block_m if n % block_m == 0 else 128
        warp_bases, num_warps = _WARP_BASES_4, 4
        group_m = 8
    grid = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    _wmma_tdm_dense_largem_kernel[(grid,)](
        A,
        B,
        out,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        out.stride(0),
        out.stride(1),
        m,
        n,
        k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=128,
        GROUP_M=group_m,
        NUM_BUFFERS=2,
        WARP_BASES=warp_bases,
        num_warps=num_warps,
        num_stages=1,
    )


def _select_split_k(ctas: int, k_tiles: int, candidates: tuple[int, ...]) -> int:
    """Return the first candidate that divides the K tiles, leaves at least
    two per split, and keeps the grid within one wave on the CUs."""
    for split in candidates:
        if k_tiles % split == 0 and k_tiles // split >= 2 and ctas * split <= _NUM_CUS:
            return split
    return 1


def _mm_a16w16_tiles(
    m: int, n: int, k: int
) -> tuple[int, int, int, int, tuple[tuple[int, int], ...], int] | None:
    """Return ``(block_m, block_n, block_k, num_buffers, warp_bases, split_k)``
    for the dense kernel, or None once 128x64 tiles alone fill the CUs."""
    if m <= 32:
        block_k = 256 if k % 256 == 0 else 128
        if m <= 16:
            return 16, 16, block_k, 6, _WARP_BASES_1, 1
        return 32, 16, block_k, 6, _WARP_BASES_M2, 1
    if m <= 128:
        block_m = 64 if m <= 64 else 128
        block_k = 256 if block_m == 64 and k % 256 == 0 else 128
        m_tiles = triton.cdiv(m, block_m)
        k_tiles = k // block_k
        split_k = _select_split_k(m_tiles * triton.cdiv(n, 16), k_tiles, _MID_M_SPLIT_K)
        if split_k == _MID_M_SPLIT_K[0]:
            warp_bases = _WARP_BASES_M4 if block_m == 64 else _WARP_BASES_M8
            return block_m, 16, block_k, 4, warp_bases, split_k
        split_k = _select_split_k(m_tiles * triton.cdiv(n, 32), k_tiles, _MID_M_SPLIT_K)
        return block_m, 32, block_k, 4, _WARP_BASES_4, split_k
    ctas = triton.cdiv(m, 128) * triton.cdiv(n, 64)
    if ctas > _NUM_CUS:
        return None
    k_tiles = k // 128
    split_k = 2 if k_tiles % 2 == 0 and k_tiles >= 16 and 2 * ctas <= _NUM_CUS else 1
    return 128, 64, 128, 4, _WARP_BASES_8, split_k


# Rows the decode tiles below serve: verify batches of 9 to 64 requests
# (8 rows each) on dense projections, past the 64-row decode kernel, and
# mixed rounds that add prompt rows to them. 128 x 128 tiles of up to 8192
# outputs still fit one CU wave at 512 rows.
_DECODE_TILES_MIN_M = 65
_DECODE_TILES_MAX_M = 512
# Widest output the 64-row tiles take: past 128 rows 16384 outputs ran 1.4x
# slower than hipBLASLt.
_DECODE_TILES_WIDE_MAX_N = 8192
# Shortest K at which up to 128 rows of a wider output take split 128 x 64 tiles.
_DECODE_TILES_SPLIT_MIN_K = 4096


def _mm_a16w16_decode_tiles(
    m: int, n: int, k: int
) -> tuple[int, int, int, int, tuple[tuple[int, int], ...], int] | None:
    """Return dense tiles for 65 to 512 rows, or None outside them.

    One wave of programs on the CUs, each with four warps in a 2x2 grid of
    WMMA tiles. 64-row tiles with 256-wide K steps cover the batch, widening
    to 128 columns, then 128 rows, while they overfill the CUs (up to 8192
    outputs); K splits only into whole CU waves, and tiles that still
    overfill them are left to ``_mm_a16w16_tiles``. In cold-weight HIP-graph
    replays of Muse Spark's projections (256 to 8192 outputs, K 1024 to 8192)
    this ran 1.1x to 2.3x faster than ``_mm_a16w16_tiles`` where it applies.
    Up to 128 rows it also beat 128 x 64 tiles split K as deeply as the CUs
    allow, which read each activation slice once but twice the weight tiles
    per program: MI455X, us at 128 rows, 4608 x 8192 21.0 -> 15.8, 8192 x
    4096 15.2 -> 10.3, 8192 x 2048 7.9 -> 5.7, 2048 x 8192 11.0 -> 8.7,
    1024 x 8192 8.6 -> 6.5. Outputs wider than 8192 keep those split tiles up
    to 128 rows (with K from 4096) and are not tiled here past them. From 321
    to 512 rows these tiles beat hipBLASLt 1.2x to 6.9x on the same
    projections (us at 384 rows: 4096 x 8192 95.8 -> 29.9, 2304 x 8192 73.7
    -> 16.8, 1024 x 8192 58.1 -> 11.0, 8192 x 4096 64.4 -> 20.4, 8192 x 2048
    12.5 -> 10.1; 4608 x 8192 at 512 rows 65.1 -> 55.6).
    """
    if not _DECODE_TILES_MIN_M <= m <= _DECODE_TILES_MAX_M:
        return None
    if n > _DECODE_TILES_WIDE_MAX_N:
        if m > 128 or k < _DECODE_TILES_SPLIT_MIN_K:
            return None
        block_m, block_n, block_k = 128, 64, 128
    else:
        block_m, block_n = 64, 64
        if triton.cdiv(m, block_m) * triton.cdiv(n, block_n) > _NUM_CUS:
            block_n = 128
        if triton.cdiv(m, block_m) * triton.cdiv(n, block_n) > _NUM_CUS:
            block_m = 128
        block_k = 256 if block_m == 64 and k % 256 == 0 else 128
    ctas = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    if ctas > _NUM_CUS:
        return None
    k_tiles = k // block_k
    split_k = _select_split_k(ctas, k_tiles, (16, 8, 4, 2))
    return block_m, block_n, block_k, 4, _WARP_BASES_4, split_k


def _use_128_column_tiles(block_m: int, n: int) -> bool:
    """Return whether unsplit 128-column tiles beat the narrower choices.

    They read each activation tile once per 128 weight rows. Covering half
    the CUs or fewer leaves CUs idle, and past one wave two resident
    128-row programs keep only two TDM buffers each.
    """
    tiles = triton.cdiv(n, 128)
    return tiles > _NUM_CUS // 2 and (block_m < 128 or tiles <= _NUM_CUS)


def _mm_a16w16_wide_tiles(
    m: int, n: int
) -> tuple[int, int, int, int, tuple[tuple[int, int], ...], int] | None:
    """Return 128-column dense tiles for a wide output of up to 128 rows."""
    if m > 128:
        return None
    block_m = 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128
    if not _use_128_column_tiles(block_m, n):
        return None
    if block_m == 128:
        return 128, 128, 128, 4, _WARP_BASES_8, 1
    return block_m, 128, 128, 6 if block_m == 16 else 4, _WARP_BASES_N8, 1


def dense_warmup_rows_gfx1250(max_rows: int) -> tuple[int, ...]:
    """Return one row count per row class of the dense BF16 GEMMs below
    ``max_rows``, an exclusive bound.

    The 1-to-64-row WMMA GEMM and ``gluon_mm_a16w16_gfx1250`` take their
    tiles, K split and split-K reduction from the row count, so a projection
    at an unpadded row count compiles a new specialization whenever that
    count enters another class. The classes are one row; 2 to 16, 17 to 32
    and 33 to 64 rows (the row tiles); then each further 64 rows through
    ``_DECODE_TILES_MAX_M``, whose 64- and 128-row tiles size the grid, and
    from it the K split, by the 64-row count. Past that these kernels do not
    run. Projecting each class's largest count, plus ``max_rows`` itself,
    compiles every specialization a fixed weight reaches up to ``max_rows``.
    """
    tops = (
        1,
        16,
        _DENSE_ROW_TILE_32_MAX_M,
        _DENSE_MAX_M,
        *range(2 * 64, _DECODE_TILES_MAX_M + 1, 64),
    )
    return tuple(rows for rows in tops if rows < max_rows)


def use_gluon_mm_a16w16_gfx1250(m: int, k: int, n: int) -> bool:
    """Return whether the general CDNA5 BF16 GEMM accepts this shape."""
    return m >= 1 and n % 16 == 0 and k % 128 == 0


def gluon_mm_a16w16_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``A @ B.T`` from BF16 operands with FP32 accumulation on CDNA5.

    Batches the dense kernel can tile within one wave of the CUs run there,
    split along K while the tiles leave CUs idle; larger ones run on the
    large-M kernel.

    Args:
        A: BF16 activations shaped ``[M, K]`` with unit column stride.
        B: Contiguous BF16 weights shaped ``[N, K]`` on A's device.
        out_dtype: FP32 or BF16 result dtype.
        out: Optional ``[M, N]`` destination of ``out_dtype`` with unit column
            stride.

    Returns:
        The ``[M, N]`` projection, using ``out`` when supplied.
    """
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"out_dtype must be FP32 or BF16, got {out_dtype}")
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D")
    m, k = A.shape
    n = B.shape[0]
    if B.shape[1] != k:
        raise ValueError(f"B must be [N, {k}], got {tuple(B.shape)}")
    if (
        A.dtype != torch.bfloat16
        or B.dtype != torch.bfloat16
        or not A.is_cuda
        or B.device != A.device
        or A.stride(1) != 1
        or not B.is_contiguous()
    ):
        raise ValueError(
            "A must be GPU BF16 with unit column stride and B contiguous GPU "
            "BF16 colocated with A"
        )
    if not use_gluon_mm_a16w16_gfx1250(m, k, n):
        raise ValueError(
            f"BF16 GEMM needs M >= 1, N % 16 == 0 and K % 128 == 0, "
            f"got M={m}, N={n}, K={k}"
        )
    if out is None:
        out = torch.empty((m, n), device=A.device, dtype=out_dtype)
    elif (
        tuple(out.shape) != (m, n)
        or out.dtype != out_dtype
        or out.device != A.device
        or out.stride(1) != 1
    ):
        raise ValueError(
            f"out must be GPU {out_dtype} ({m}, {n}) with unit column stride"
        )

    tiles = _mm_a16w16_dense_tiles(m, n, k)
    if tiles is None:
        _launch_largem(A, B, out)
        return out
    block_m, block_n, block_k, num_buffers, warp_bases, split_k = tiles
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_buffers=num_buffers,
        warp_bases=warp_bases,
        counters=None,
        split_k=split_k,
    )
    return out


def _mm_a16w16_dense_tiles(
    m: int, n: int, k: int
) -> tuple[int, int, int, int, tuple[tuple[int, int], ...], int | None] | None:
    """Return dense WMMA tiles for ``gluon_mm_a16w16_gfx1250``, or ``None``."""
    return (
        _mm_a16w16_wide_tiles(m, n)
        or _mm_a16w16_decode_tiles(m, n, k)
        or _mm_a16w16_tiles(m, n, k)
    )


# Map from served dense GEMM kernel name to REDUCE_FROM_ZERO:
# gluon_wmma_dense_gemv_gfx1250 reduces in-kernel from split 0 (False);
# gluon_mm_a16w16_gfx1250 reduces in a separate launch from 0.0 (True).
DENSE_SILU_AND_MUL_GEMMS: dict[str, bool] = {
    "gluon_wmma_dense_gemv_gfx1250": False,
    "gluon_mm_a16w16_gfx1250": True,
}


def _silu_and_mul_tiles_for_kernel(
    m: int, n: int, k: int, kernel_name: str
) -> tuple[int, int, int, int, tuple[tuple[int, int], ...], int | None] | None:
    if m < 1 or k % 128 != 0 or n % 2 != 0:
        return None
    if kernel_name == "gluon_wmma_dense_gemv_gfx1250":
        if not use_gluon_wmma_dense_gfx1250(m, k, n):
            return None
        tiles = _wmma_dense_tiles(m, n, k, None)
    elif kernel_name == "gluon_mm_a16w16_gfx1250":
        if not use_gluon_mm_a16w16_gfx1250(m, k, n):
            return None
        tiles = _mm_a16w16_dense_tiles(m, n, k)
    else:
        return None
    if tiles is None or (n // 2) % tiles[1] != 0:
        return None
    return tiles


def gluon_wmma_dense_gemv_silu_and_mul_num_counters_gfx1250(
    m: int, n: int, k: int
) -> int:
    """Return the int32 counter count needed by :func:`gluon_wmma_dense_gemv_silu_and_mul_gfx1250`."""
    tiles = _silu_and_mul_tiles_for_kernel(m, n, k, "gluon_wmma_dense_gemv_gfx1250")
    if tiles is None:
        return 0
    return triton.cdiv(m, tiles[0]) * (n // (2 * tiles[1]))


def supports_gluon_wmma_dense_gemv_silu_and_mul_gfx1250(m: int, n: int, k: int) -> bool:
    """Return whether fused gate_up + SiLU*mul matches ``gluon_wmma_dense_gemv_gfx1250``."""
    return (
        _silu_and_mul_tiles_for_kernel(m, n, k, "gluon_wmma_dense_gemv_gfx1250")
        is not None
    )


def gluon_mm_a16w16_silu_and_mul_num_counters_gfx1250(m: int, n: int, k: int) -> int:
    """Return the int32 counter count needed by :func:`gluon_mm_a16w16_silu_and_mul_gfx1250`."""
    tiles = _silu_and_mul_tiles_for_kernel(m, n, k, "gluon_mm_a16w16_gfx1250")
    if tiles is None:
        return 0
    return triton.cdiv(m, tiles[0]) * (n // (2 * tiles[1]))


def supports_gluon_mm_a16w16_silu_and_mul_gfx1250(m: int, n: int, k: int) -> bool:
    """Return whether fused gate_up + SiLU*mul matches ``gluon_mm_a16w16_gfx1250``."""
    return (
        _silu_and_mul_tiles_for_kernel(m, n, k, "gluon_mm_a16w16_gfx1250") is not None
    )


def _run_dense_silu_and_mul_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    counters: torch.Tensor,
    *,
    kernel_name: str,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D")
    m, k = A.shape
    n = B.shape[0]
    if B.shape[1] != k:
        raise ValueError(f"B must be [N, {k}], got {tuple(B.shape)}")
    if (
        A.dtype != torch.bfloat16
        or B.dtype != torch.bfloat16
        or not A.is_cuda
        or B.device != A.device
        or A.stride(1) != 1
        or not B.is_contiguous()
    ):
        raise ValueError(
            "A must be GPU BF16 with unit column stride and B contiguous GPU "
            "BF16 colocated with A"
        )
    tiles = _silu_and_mul_tiles_for_kernel(m, n, k, kernel_name)
    if tiles is None:
        raise ValueError(
            f"{kernel_name} silu_and_mul unsupported shape M={m}, N={n}, K={k}"
        )
    half_n = n // 2
    if out is None:
        out = torch.empty((m, half_n), device=A.device, dtype=torch.bfloat16)
    elif (
        tuple(out.shape) != (m, half_n)
        or out.dtype != torch.bfloat16
        or out.device != A.device
        or out.stride(1) != 1
    ):
        raise ValueError(
            f"out must be GPU bfloat16 ({m}, {half_n}) with unit column stride"
        )
    block_m, block_n, block_k, num_buffers, warp_bases, split_k = tiles
    effective_split_k = (
        _dense_split_k(n, block_n, k // block_k, num_buffers)
        if split_k is None
        else split_k
    )
    if (
        effective_split_k == 1
        and block_m <= _DISPATCH_ORDER_MAX_BLOCK_M
        and not _use_half_stages(block_m, block_n, block_k)
        and half_n % block_n == 0
    ):
        grid_n = half_n // block_n
        grid_m = triton.cdiv(m, block_m)
        paired_buffers = _dense_num_buffers(
            min(num_buffers, _PAIRED_SILU_BUFFERS),
            k // block_k,
            grid_n * grid_m,
            block_m=block_m,
            block_n=2 * block_n,
            block_k=block_k,
        )
        _wmma_tdm_dense_paired_silu_kernel[(grid_n, 1, grid_m)](
            A,
            B,
            out,
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(1),
            out.stride(0),
            out.stride(1),
            m,
            HALF_N=half_n,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            NUM_BUFFERS=paired_buffers,
            K=k,
            WARP_BASES=warp_bases,
            NUM_XCDS=1,
            num_warps=1 << len(warp_bases),
            num_stages=1,
            waves_per_eu=1,
            **extern_compile_options(),
        )
        return out
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_buffers=num_buffers,
        warp_bases=warp_bases,
        counters=counters,
        split_k=split_k,
        silu_and_mul=True,
        reduce_from_zero=DENSE_SILU_AND_MUL_GEMMS[kernel_name],
    )
    return out


def gluon_wmma_dense_gemv_silu_and_mul_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    counters: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bitwise fused ``gluon_wmma_dense_gemv_gfx1250`` + ``silu_and_mul`` on CDNA5."""
    return _run_dense_silu_and_mul_gfx1250(
        A,
        B,
        counters,
        kernel_name="gluon_wmma_dense_gemv_gfx1250",
        out=out,
    )


def gluon_mm_a16w16_silu_and_mul_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    counters: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bitwise fused ``gluon_mm_a16w16_gfx1250`` + ``silu_and_mul`` on CDNA5."""
    return _run_dense_silu_and_mul_gfx1250(
        A,
        B,
        counters,
        kernel_name="gluon_mm_a16w16_gfx1250",
        out=out,
    )


@dataclasses.dataclass(frozen=True)
class DenseHeadPrologue:
    """The GQA prologue a qkv projection's epilogue applies to its heads."""

    q_out: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    slots: torch.Tensor
    q_weight: torch.Tensor
    k_weight: torch.Tensor
    cos_sin: torch.Tensor
    positions: torch.Tensor
    eps: float
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    row_lanes: int

    @property
    def num_heads(self) -> int:
        return self.num_q_heads + 2 * self.num_kv_heads

    def kernel_args(self) -> dict:
        k_cache = self.k_cache
        return {
            "q_out_ptr": self.q_out,
            "k_cache_ptr": k_cache,
            "v_cache_ptr": self.v_cache,
            "slots_ptr": self.slots,
            "q_weight_ptr": self.q_weight,
            "k_weight_ptr": self.k_weight,
            "cos_sin_ptr": self.cos_sin,
            "positions_ptr": self.positions,
            "num_rows": self.slots.numel(),
            "cos_sin_stride": self.cos_sin.stride(0),
            "cache_stride_p": k_cache.stride(0),
            "cache_stride_s": k_cache.stride(1),
            "cache_stride_h": k_cache.stride(2),
            "cache_page_size": k_cache.shape[1],
            "HEAD_PROLOGUE": True,
            "NUM_Q_HEADS": self.num_q_heads,
            "NUM_KV_HEADS": self.num_kv_heads,
            "HEAD_DIM": self.head_dim,
            "EPS": self.eps,
            "ROW_LANES": self.row_lanes,
        }


def _mm_a16w16_dense_tiles(
    m: int, n: int, k: int
) -> tuple[int, int, int, int, tuple[tuple[int, int], ...], int] | None:
    """The dense tiles :func:`gluon_mm_a16w16_gfx1250` runs ``[M, N, K]`` on, or
    None for the large-M kernel."""
    return (
        _mm_a16w16_wide_tiles(m, n)
        or _mm_a16w16_decode_tiles(m, n, k)
        or _mm_a16w16_tiles(m, n, k)
    )


DENSE_HEAD_PROLOGUE_GEMMS = {
    "gluon_mm_a16w16_gfx1250": True,
    "gluon_wmma_dense_gemv_gfx1250": False,
}


def _mm_a16w16_head_tiles(
    m: int, n: int, k: int, head_dim: int, gemm: str
) -> tuple[int, int, int, int, tuple[tuple[int, int], ...], int | None] | None:
    if gemm == "gluon_mm_a16w16_gfx1250":
        tiles = _mm_a16w16_dense_tiles(m, n, k)
    elif gemm == "gluon_wmma_dense_gemv_gfx1250":
        tiles = (
            _wmma_dense_tiles(m, n, k, None)
            if use_gluon_wmma_dense_gfx1250(m, k, n)
            else None
        )
    else:
        raise ValueError(f"the head prologue repeats no GEMM named {gemm}")
    if tiles is None or head_dim % tiles[1] or n % head_dim:
        return None
    return tiles


def supports_gluon_mm_a16w16_gqa_prologue_gfx1250(
    m: int, n: int, k: int, head_dim: int, plain_mm_kernel: str
) -> bool:
    return (
        plain_mm_kernel in DENSE_HEAD_PROLOGUE_GEMMS
        and use_gluon_mm_a16w16_gfx1250(m, k, n)
        and head_dim == 128
        and _mm_a16w16_head_tiles(m, n, k, head_dim, plain_mm_kernel) is not None
    )


def gluon_mm_a16w16_gqa_prologue_num_counters_gfx1250(m: int, num_heads: int) -> int:
    return triton.cdiv(m, 16) * num_heads


def gluon_mm_a16w16_gqa_prologue_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    counters: torch.Tensor,
    prologue: DenseHeadPrologue,
    *,
    gemm: str,
) -> torch.Tensor:
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D")
    m, k = A.shape
    n = B.shape[0]
    if (
        A.dtype != torch.bfloat16
        or B.dtype != torch.bfloat16
        or not A.is_cuda
        or B.device != A.device
        or A.stride(1) != 1
        or not B.is_contiguous()
        or B.shape[1] != k
    ):
        raise ValueError(
            "A must be GPU BF16 [M, K] with unit column stride and B contiguous "
            "GPU BF16 [N, K] colocated with A"
        )
    d = prologue.head_dim
    if prologue.row_lanes not in (16, 32):
        raise ValueError(f"a head row spans 16 or 32 lanes, not {prologue.row_lanes}")
    if n != prologue.num_heads * d:
        raise ValueError(f"B has {n} rows, not {prologue.num_heads} heads of {d}")
    if not supports_gluon_mm_a16w16_gqa_prologue_gfx1250(m, n, k, d, gemm):
        raise ValueError(
            f"gluon_mm_a16w16_gqa_prologue_gfx1250 unsupported shape M={m}, N={n}, K={k}"
        )
    q = prologue.q_out
    if (
        tuple(q.shape) != (m, prologue.num_q_heads * d)
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
    ):
        raise ValueError(
            f"q_out must be contiguous BF16 ({m}, {prologue.num_q_heads * d})"
        )
    for name, cache in (("k_cache", prologue.k_cache), ("v_cache", prologue.v_cache)):
        if (
            cache.dtype != torch.bfloat16
            or cache.ndim != 4
            or cache.shape[2:] != (prologue.num_kv_heads, d)
            or cache.stride(-1) != 1
            or cache.stride() != prologue.k_cache.stride()
        ):
            raise ValueError(
                f"{name} must be BF16 [pages, page_size, {prologue.num_kv_heads}, {d}]"
            )
    block_m, block_n, block_k, num_buffers, warp_bases, split_k = _mm_a16w16_head_tiles(
        m, n, k, d, gemm
    )
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        None,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_buffers=num_buffers,
        warp_bases=warp_bases,
        counters=counters,
        split_k=split_k,
        head_prologue=prologue,
        head_prologue_separate=DENSE_HEAD_PROLOGUE_GEMMS[gemm],
    )
    return q


def _mm_a16w16_fp8_tiles(
    m: int, n: int, k: int
) -> tuple[int, int, int, int, tuple[tuple[int, int], ...], int] | None:
    """Return the dense tiles for a quantized ``[M, N]`` result, or None.

    The split-K reduction writes the codes, so up to 32 rows trade the
    unsplit tiles for 32-column tiles split K in two.
    """
    if m <= 32:
        block_k = 256 if k % 256 == 0 else 128
        if (k // block_k) % 2 or k // block_k < 4:
            return None
        if m <= 16:
            return 16, 32, block_k, 6, _WARP_BASES_2, 2
        return 32, 32, block_k, 6, _WARP_BASES_4, 2
    tiles = _mm_a16w16_tiles(m, n, k)
    return tiles if tiles is not None and tiles[5] > 1 else None


def supports_gluon_grouped_mm_a16w16_fp8_gfx1250(
    m: int, g: int, n: int, k: int
) -> bool:
    """Return whether the grouped GEMM can quantize its output here: the
    dense tiles split K, so the reduction writes the codes."""
    if not use_gluon_mm_a16w16_gfx1250(m, k, n) or n % 32:
        return False
    return _mm_a16w16_fp8_tiles(m, g * n, k) is not None


def gluon_grouped_mm_a16w16_gfx1250(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None,
    quantize: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute ``out[:, g] = x[:, g] @ weight[g].T`` for every group in one grid.

    Batches the dense tiles cover run every group in one launch (plus the
    split-K reduction); larger ones run ``gluon_mm_a16w16_gfx1250`` per group.

    Args:
        x: BF16 ``[M, G, K]`` with unit inner stride; token and group strides
            are free (e.g. a slice of padded attention heads).
        weight: Contiguous BF16 ``[G, N, K]`` on x's device.
        out: Optional contiguous BF16 ``[M, G, N]`` destination; None with
            ``quantize``.
        quantize: Return instead the group-32 E4M3 codes ``[M, G * N]`` and
            uint8 UE8M0 scales ``[M, G * N / 32]`` of the BF16 result, which
            needs ``supports_gluon_grouped_mm_a16w16_fp8_gfx1250``.

    Returns:
        BF16 ``[M, G, N]``, or (codes, scales) with ``quantize``.
    """
    if x.ndim != 3 or weight.ndim != 3:
        raise ValueError("grouped GEMM expects [M, G, K] and [G, N, K]")
    m, g, k = x.shape
    n = weight.shape[1]
    if weight.shape[0] != g or weight.shape[2] != k:
        raise ValueError("grouped GEMM group/K mismatch")
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_cuda
        or weight.device != x.device
        or x.stride(2) != 1
        or not weight.is_contiguous()
    ):
        raise ValueError(
            "x must be GPU BF16 with unit inner stride and weight contiguous "
            "GPU BF16 colocated with x"
        )
    if not use_gluon_mm_a16w16_gfx1250(m, k, n):
        raise ValueError(
            f"grouped GEMM needs M >= 1, N % 16 == 0 and K % 128 == 0, "
            f"got M={m}, N={n}, K={k}"
        )
    if quantize:
        if out is not None:
            raise ValueError("the quantized grouped GEMM allocates its output")
        if not supports_gluon_grouped_mm_a16w16_fp8_gfx1250(m, g, n, k):
            raise ValueError(f"no split-K grouped tiles for M={m} G={g} N={n} K={k}")
        tiles = _mm_a16w16_fp8_tiles(m, g * n, k)
        fp8_out = (
            torch.empty((m, g * n), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((m, g * n // 32), dtype=torch.uint8, device=x.device),
        )
    else:
        # The decode tiles too, as the dense GEMM picks them, when each
        # group's columns fill whole tiles.
        tiles = _mm_a16w16_decode_tiles(m, g * n, k)
        if tiles is None or n % tiles[1]:
            tiles = _mm_a16w16_tiles(m, g * n, k)
        fp8_out = None
        if out is None:
            out = torch.empty((m, g, n), dtype=x.dtype, device=x.device)
        elif (
            tuple(out.shape) != (m, g, n)
            or out.dtype != x.dtype
            or out.device != x.device
            or not out.is_contiguous()
        ):
            raise ValueError(f"out must be contiguous GPU BF16 ({m}, {g}, {n})")
        if tiles is None:
            for group in range(g):
                gluon_mm_a16w16_gfx1250(
                    x[:, group], weight[group], x.dtype, out=out[:, group]
                )
            return out
    block_m, block_n, block_k, num_buffers, warp_bases, split_k = tiles
    _launch_wmma_tdm_dense_tiles(
        x,
        weight,
        out,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_buffers=num_buffers,
        warp_bases=warp_bases,
        counters=None,
        split_k=split_k,
        fp8_out=fp8_out,
    )
    return out if fp8_out is None else fp8_out


def _alloc_split_k_partial(
    split_k: int,
    m: int,
    groups: int,
    n: int,
    device: torch.device,
) -> torch.Tensor:
    # buffer_store scales int32 element offsets to bytes in a descriptor
    # spanning less than 2 GiB. Each group rebases the pointer by group * N
    # but consecutive rows still have the full groups * N stride.
    cols = groups * n
    span_bytes = ((split_k * m - 1) * cols + n) * torch.float32.itemsize
    if span_bytes >= 1 << 31:
        raise ValueError(
            f"FP32 partial span must be below 2 GiB per group, got {span_bytes} bytes "
            f"for split_k={split_k}, M={m}, groups={groups}, N={n}"
        )
    return torch.empty((split_k, m, cols), device=device, dtype=torch.float32)


__all__ = [
    "use_gluon_largem_gfx1250",
    "use_gluon_mm_a16w16_gfx1250",
    "supports_gluon_grouped_mm_a16w16_fp8_gfx1250",
    "gluon_grouped_mm_a16w16_gfx1250",
    "use_gluon_wmma_dense_gfx1250",
    "gluon_mm_a16w16_gfx1250",
    "gluon_mm_a16w16_largem_gfx1250",
    "gluon_wmma_tdm_dense_gfx1250",
    "gluon_wmma_tdm_kda_qkvfab_gfx1250",
    "gluon_wmma_tdm_mla_qkv_gate_gfx1250",
    "gluon_wmma_tdm_add3_m16_gfx1250",
    "triton_mm_a16w16_add3_m16_gfx1250",
]
