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

"""Weight-only FP8 decode GEMV on CDNA5: 16-bit rows times an E4M3 weight.

The weight streams through LDS by TDM at one byte an element; each wave
converts its WMMA operand to the activation's 16-bit type in registers, so
products are exact and the FP32 sums differ from the reference only in
order. The per-row (output channel) FP32 scale multiplies the FP32 sum once.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
    _REDUCE_BLOCK_N,
    gluon_wmma_dense_reduce_gfx1250,
)

__all__ = [
    "GEMV_A16W8_MAX_M",
    "launch_gluon_gemv_a16w8_gfx1250",
    "supports_gluon_gemv_a16w8_gfx1250",
]

# Rows one launch takes.
GEMV_A16W8_MAX_M = 32
# MI455X, 8 rows, 8192-hidden projections: 64 columns (four waves) and
# 256-byte K tiles eight deep led every shape swept.
_BLOCK_M = 16
_BLOCK_N = 64
_BLOCK_K = 256
_NUM_BUFFERS = 8
_WARP_BASES = ((0, 1), (0, 2))
# Two K splits when the column tiles leave half the CUs idle (8192 x 8192:
# 7.4 us split, 8.9 unsplit) and each split keeps a full buffer ring.
_NUM_CUS = 256
# 17-32 rows as one 32-row tile once two 16-row tiles' programs pass one per
# CU: the second tile's programs then run after the first's and stream the
# weight from HBM again. Below that both tiles run together and share it
# through L2, and the 16-row tile's lighter programs stay ahead. MI455X,
# 32 rows, cold weights, us: 14336 x 8192 17.7 -> 13.1, 8192 x 7168 (split)
# 12.7 -> 9.3, 50512 x 8192 65.0 -> 49.7; kept 16-row: 2560 x 8192 (split)
# 7.3 against 8.8, 8192 x 2048 4.3 against 4.6. Six buffers keep the wider
# stages within LDS (eight measured 0.2-0.6 us slower).
_WIDE_BLOCK_M = 32
_WIDE_NUM_BUFFERS = 6
# 16-row tiles take 128 columns over eight waves when that needs no more
# rounds of programs over the CUs, a 128-column round counting as two
# 64-column rounds: each program then keeps twice the bytes in flight.
# MI455X, cold weights, 8 rows, K 8192, us (64 -> 128 columns): N 18432
# 16.1 -> 13.1, 24576 17.6 -> 14.5, 32768 19.4 -> 17.5, 50512 (DFlash2 LM
# head shard at TP4) 35.7 -> 29.4, 65536 43.0 -> 35.2; kept: 14336 9.5
# against 12.3 (one round against two), 40960 27.4 against 27.7 (three
# against four). 32-row tiles of 128 columns were slower on every shape. Six
# buffers keep the stages within LDS (five and seven within 0.5 us).
_WIDE_N_BLOCK_N = 128
_WIDE_N_NUM_BUFFERS = 6
_WIDE_N_WARP_BASES = ((0, 1), (0, 2), (0, 4))


def _launch_metadata(grid, kernel, args):
    m, n, k = args["ACTUAL_M"], args["N"], args["K"]
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}, split={args['SPLIT_K']}]",
        "flops16": 2 * m * n * k,
        "bytes": n * k + 2 * m * (n + k),
    }


@gluon.jit(
    do_not_specialize=["ACTUAL_M", "split_stride"],
    launch_metadata=_launch_metadata,
)
def gluon_gemv_a16w8_gfx1250(
    a_ptr,
    b_ptr,
    scale_ptr,
    out_ptr,
    stride_am,
    stride_om,
    partial_ptr,
    split_stride,
    ACTUAL_M,
    N,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    K: gl.constexpr,
    SPLIT_K: gl.constexpr,
    WARP_BASES: gl.constexpr,
    EVEN_N: gl.constexpr,
):
    """``out = (a @ b.T) * scale`` for one (column tile, K split, row tile).

    ``a`` is ``[ACTUAL_M, K]`` 16-bit, ``b`` a contiguous ``[N, K]`` E4M3
    weight, ``scale`` its ``N`` FP32 row scales. One split stores ``out``;
    several store scaled FP32 partials (``[SPLIT_K, ACTUAL_M, N]``) for the
    dense GEMM's split-order reduction. The K loop follows
    ``_wmma_tdm_dense_kernel``: NUM_BUFFERS - 1 tiles in flight and two
    accumulators over each tile's halves.
    """
    pid_n = gl.program_id(0)
    pid_split = gl.program_id(1)
    off_m = gl.program_id(2) * BLOCK_M

    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=WARP_BASES,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    smem_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [BLOCK_M, BLOCK_K], [1, 0]
    )
    smem_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 16]], [BLOCK_N, BLOCK_K], [1, 0]
    )
    a_bufs = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_M, BLOCK_K], smem_a
    )
    b_bufs = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_N, BLOCK_K], smem_b
    )
    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr + off_m * stride_am,
        shape=(ACTUAL_M - off_m, K),
        strides=(stride_am, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=smem_a,
    )
    if EVEN_N:
        b_rows = BLOCK_N
    else:
        b_rows = N - pid_n * BLOCK_N
    # Wide weights pass 2^31 bytes: the tile's base offset is int64.
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + (pid_n * BLOCK_N).to(gl.int64) * K,
        shape=(b_rows, K),
        strides=(K, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=smem_b,
    )

    num_k_tiles: gl.constexpr = K // BLOCK_K // SPLIT_K
    k_base = pid_split * num_k_tiles
    for tile in gl.static_range(min(NUM_BUFFERS - 1, num_k_tiles)):
        offset = (k_base + tile) * BLOCK_K
        gl.amd.cdna5.tdm.async_load(a_desc, [0, offset], a_bufs.index(tile))
        gl.amd.cdna5.tdm.async_load(b_desc, [0, offset], b_bufs.index(tile))

    half_k: gl.constexpr = BLOCK_K // 2
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    acc_hi = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    gl.amd.cdna5.tdm.async_wait(2 * (min(NUM_BUFFERS - 1, num_k_tiles) - 1))
    a_lo = a_bufs.index(0).slice(0, half_k, 1).load(layout=dot_a)
    b_lo = b_bufs.index(0).slice(0, half_k, 1).permute([1, 0]).load(layout=dot_b)
    a_hi = a_bufs.index(0).slice(half_k, half_k, 1).load(layout=dot_a)
    b_hi = b_bufs.index(0).slice(half_k, half_k, 1).permute([1, 0]).load(layout=dot_b)
    for tile in gl.static_range(num_k_tiles):
        if tile + NUM_BUFFERS - 1 < num_k_tiles:
            # This buffer held tile - 1, which is already in registers.
            offset = (k_base + tile + NUM_BUFFERS - 1) * BLOCK_K
            buffer = (tile + NUM_BUFFERS - 1) % NUM_BUFFERS
            gl.amd.cdna5.tdm.async_load(a_desc, [0, offset], a_bufs.index(buffer))
            gl.amd.cdna5.tdm.async_load(b_desc, [0, offset], b_bufs.index(buffer))
        if tile + 1 < num_k_tiles:
            gl.amd.cdna5.tdm.async_wait(
                2 * (min(tile + NUM_BUFFERS - 1, num_k_tiles - 1) - tile - 1)
            )
            buffer = (tile + 1) % NUM_BUFFERS
            next_a_lo = a_bufs.index(buffer).slice(0, half_k, 1).load(layout=dot_a)
            next_b_lo = (
                b_bufs.index(buffer)
                .slice(0, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_b)
            )
            next_a_hi = a_bufs.index(buffer).slice(half_k, half_k, 1).load(layout=dot_a)
            next_b_hi = (
                b_bufs.index(buffer)
                .slice(half_k, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_b)
            )
        # E4M3 values are exact in the 16-bit activation type.
        acc = gl.amd.cdna5.wmma(a_lo, b_lo.to(a_ptr.dtype.element_ty), acc)
        acc_hi = gl.amd.cdna5.wmma(a_hi, b_hi.to(a_ptr.dtype.element_ty), acc_hi)
        if tile + 1 < num_k_tiles:
            a_lo = next_a_lo
            b_lo = next_b_lo
            a_hi = next_a_hi
            b_hi = next_b_hi
    acc = acc + acc_hi
    gl.amd.cdna5.tdm.async_wait(0)

    tile_m = off_m + gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma_layout))
    tile_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma_layout))
    mask = tile_m[:, None] < ACTUAL_M
    if not EVEN_N:
        mask = mask & (tile_n[None, :] < N)
    scale = gl.load(scale_ptr + tile_n, mask=tile_n < N, other=0.0)
    acc = acc * scale[None, :]
    if SPLIT_K == 1:
        gl.amd.cdna5.buffer_store(
            acc.to(out_ptr.dtype.element_ty),
            out_ptr,
            (tile_m[:, None] * stride_om + tile_n[None, :]).to(gl.int32),
            mask=mask,
        )
    else:
        gl.amd.cdna5.buffer_store(
            acc,
            partial_ptr,
            (pid_split * split_stride + tile_m[:, None] * N + tile_n[None, :]).to(
                gl.int32
            ),
            mask=mask,
        )


def supports_gluon_gemv_a16w8_gfx1250(m: int, n: int, k: int) -> bool:
    """Shapes the GEMV takes: up to 32 rows and K whole 256-value tiles, at
    least two of them (the TDM ring needs one ahead of the one computing)."""
    return 1 <= m <= GEMV_A16W8_MAX_M and n >= 1 and k % _BLOCK_K == 0 and k >= 512


def _split_k(n: int, k: int) -> int:
    k_tiles = k // _BLOCK_K
    if (
        triton.cdiv(n, _BLOCK_N) * 2 <= _NUM_CUS
        and k_tiles % 2 == 0
        and k_tiles // 2 >= _NUM_BUFFERS
    ):
        return 2
    return 1


def _block_m(m: int, n: int, split_k: int) -> int:
    """Rows per tile: one 32-row tile for 17-32 rows when two 16-row tiles'
    programs would pass one per CU, else 16."""
    if (
        m > _BLOCK_M
        and triton.cdiv(n, _BLOCK_N) * split_k * triton.cdiv(m, _BLOCK_M) > _NUM_CUS
    ):
        return _WIDE_BLOCK_M
    return _BLOCK_M


def _wide_columns(n: int, split_k: int, block_m: int) -> bool:
    """Whether a launch takes 128-column tiles: 16-row tiles only, and only
    when they take no more CU rounds than 64-column tiles, counting each
    128-column round as two."""
    if block_m != _BLOCK_M:
        return False
    rounds = triton.cdiv(triton.cdiv(n, _BLOCK_N) * split_k, _NUM_CUS)
    wide_rounds = triton.cdiv(triton.cdiv(n, _WIDE_N_BLOCK_N) * split_k, _NUM_CUS)
    return rounds > 1 and 2 * wide_rounds <= rounds


def launch_gluon_gemv_a16w8_gfx1250(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``out = (x @ weight.T) * weight_scale`` with an E4M3 weight.

    Args:
        x: ``[M, K]`` BF16 or FP16 activations with a unit inner stride.
        weight: Contiguous ``[N, K]`` ``float8_e4m3fn`` weight.
        weight_scale: Contiguous FP32 scale of each weight row, ``N`` elements.
        out: ``[M, N]`` destination in ``x``'s dtype with a unit inner stride.

    Returns:
        ``out``.
    """
    m, k = x.shape
    n = weight.shape[0]
    if not supports_gluon_gemv_a16w8_gfx1250(m, n, k):
        raise ValueError(f"unsupported FP8-weight GEMV shape M={m}, N={n}, K={k}")
    if (
        x.stride(1) != 1
        or out.stride(1) != 1
        or not weight.is_contiguous()
        or weight.dtype != torch.float8_e4m3fn
        or out.dtype != x.dtype
    ):
        raise ValueError(
            "x and out need a unit inner stride and x's dtype; weight a "
            "contiguous E4M3 tensor"
        )
    split_k = _split_k(n, k)
    partial = (
        torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
        if split_k > 1
        else out
    )
    block_m = _block_m(m, n, split_k)
    if _wide_columns(n, split_k, block_m):
        block_n, num_buffers, warp_bases = (
            _WIDE_N_BLOCK_N,
            _WIDE_N_NUM_BUFFERS,
            _WIDE_N_WARP_BASES,
        )
    else:
        block_n = _BLOCK_N
        num_buffers = _WIDE_NUM_BUFFERS if block_m == _WIDE_BLOCK_M else _NUM_BUFFERS
        warp_bases = _WARP_BASES
    gluon_gemv_a16w8_gfx1250[
        (triton.cdiv(n, block_n), split_k, triton.cdiv(m, block_m))
    ](
        x,
        weight,
        weight_scale,
        out,
        x.stride(0),
        out.stride(0),
        partial,
        m * n,
        m,
        n,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=_BLOCK_K,
        NUM_BUFFERS=min(num_buffers, k // _BLOCK_K // split_k),
        K=k,
        SPLIT_K=split_k,
        WARP_BASES=warp_bases,
        EVEN_N=n % block_n == 0,
        num_warps=1 << len(warp_bases),
        num_stages=1,
        waves_per_eu=1,
    )
    if split_k > 1:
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
    return out
