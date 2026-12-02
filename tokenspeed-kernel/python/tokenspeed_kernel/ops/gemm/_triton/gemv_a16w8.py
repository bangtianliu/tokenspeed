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

"""Weight-only FP8 GEMV for up to 32 decode rows (portable Triton)."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.workspace import zeroed_state

# Rows one launch takes, padded to a 16- or 32-row WMMA/MMA tile.
A16W8_MAX_M = 32
# Weight rows (output columns) a program streams, and K values per step.
# Swept on MI455X over 8192-hidden projections at 8 and 32 rows: 64 x 128
# with four warps led at every shape.
_BLOCK_N = 64
_BLOCK_K = 128
_NUM_WARPS = 4
# K splits: the most of 4, 2 or 1 that keeps the grid within four programs
# a CU and each split at least this many K values. A narrow output (8192 x
# 8192: 128 column tiles) needs the splits to fill the CUs; short rows
# (K = 2048) lose more to the extra partials than they gain.
_MAX_PROGRAMS_PER_CU = 4
_MIN_SPLIT_K_SPAN = 1024


@triton.jit(do_not_specialize=["M"])
def _gemv_a16w8_kernel(
    x_ptr,
    w_ptr,
    scale_ptr,
    out_ptr,
    partial_ptr,
    counter_ptr,
    M,
    N,
    stride_xm,
    stride_om,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """``out = (x @ w.T) * scale`` for one column tile and one K split.

    E4M3 values are exact in 16-bit floats, so each product is exact and the
    FP32 sums differ from the reference only in order. With several splits,
    each program stores its FP32 partial and counts its arrival; the last to
    arrive sums the partials in split order (so the result does not depend
    on arrival order), scales, rounds once, and rezeroes the counter.
    """
    tile = tl.program_id(0)
    split = tl.program_id(1)
    n0 = tile * BLOCK_N
    rows = tl.arange(0, BLOCK_M)
    cols = n0 + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    row_ok = rows < M
    col_ok = cols < N
    K_SPLIT: tl.constexpr = triton.cdiv(triton.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
    k0 = split * K_SPLIT
    # The tile's weight rows start past 2^31 bytes for wide weights; offsets
    # inside the tile (64 rows of K) stay int32.
    w_ptrs = (
        w_ptr + n0.to(tl.int64) * K + tl.arange(0, BLOCK_N)[:, None] * K + ks[None, :]
    )
    x_ptrs = x_ptr + rows[:, None] * stride_xm + ks[None, :]
    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for k in range(k0, tl.minimum(k0 + K_SPLIT, K), BLOCK_K):
        k_ok = (k + ks) < K
        x = tl.load(x_ptrs + k, mask=row_ok[:, None] & k_ok[None, :], other=0.0)
        # Each weight element is read once per call: skip the caches.
        w = tl.load(
            w_ptrs + k,
            mask=col_ok[:, None] & k_ok[None, :],
            other=0.0,
            cache_modifier=".cg",
        )
        acc = tl.dot(x, tl.trans(w.to(x.dtype)), acc)
    out_ptrs = out_ptr + rows[:, None] * stride_om + cols[None, :]
    out_mask = row_ok[:, None] & col_ok[None, :]
    if SPLIT_K == 1:
        scale = tl.load(scale_ptr + cols, mask=col_ok, other=0.0)
        tl.store(
            out_ptrs, (acc * scale[None, :]).to(out_ptr.dtype.element_ty), mask=out_mask
        )
    else:
        TILE: tl.constexpr = BLOCK_M * BLOCK_N
        partial_ptrs = (
            partial_ptr
            + tile.to(tl.int64) * (SPLIT_K * TILE)
            + tl.arange(0, BLOCK_M)[:, None] * BLOCK_N
            + tl.arange(0, BLOCK_N)[None, :]
        )
        # A tile's programs can run on different XCDs: ".cg" stores and loads
        # work at device scope, and the arrival releases this program's
        # partial and acquires the others' for the last one.
        tl.store(partial_ptrs + split * TILE, acc, cache_modifier=".cg")
        tl.debug_barrier()
        arrived = tl.atomic_add(counter_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT_K - 1:
            total = tl.load(partial_ptrs, cache_modifier=".cg")
            for s in tl.static_range(1, SPLIT_K):
                total += tl.load(partial_ptrs + s * TILE, cache_modifier=".cg")
            scale = tl.load(scale_ptr + cols, mask=col_ok, other=0.0)
            tl.store(
                out_ptrs,
                (total * scale[None, :]).to(out_ptr.dtype.element_ty),
                mask=out_mask,
            )
            tl.store(counter_ptr + tile, 0)


def _split_k(n: int, k: int, cu_count: int) -> int:
    tiles = triton.cdiv(n, _BLOCK_N)
    for split in (4, 2):
        if (
            tiles * split <= _MAX_PROGRAMS_PER_CU * cu_count
            and k // split >= _MIN_SPLIT_K_SPAN
        ):
            return split
    return 1


def triton_gemv_a16w8(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``out = (x @ weight.T) * weight_scale`` with an E4M3 weight read once.

    Args:
        x: ``[M, K]`` 16-bit activations, ``1 <= M <= 32``, unit inner stride.
        weight: Contiguous ``[N, K]`` ``float8_e4m3fn`` weight.
        weight_scale: Contiguous FP32 scale of each weight row, ``N`` elements.
        out: ``[M, N]`` destination in ``x``'s dtype with a unit inner stride.

    Returns:
        ``out``.
    """
    m, k = x.shape
    n = weight.shape[0]
    if not 1 <= m <= A16W8_MAX_M:
        raise ValueError(f"x must have 1 to {A16W8_MAX_M} rows, got {m}")
    if x.stride(1) != 1 or out.stride(1) != 1 or not weight.is_contiguous():
        raise ValueError("x and out need a unit inner stride; weight contiguous")
    block_m = 16 if m <= 16 else 32
    tiles = triton.cdiv(n, _BLOCK_N)
    split_k = _split_k(
        n, k, torch.cuda.get_device_properties(x.device).multi_processor_count
    )
    if split_k > 1:
        partial = torch.empty(
            (tiles * split_k * block_m * _BLOCK_N,),
            dtype=torch.float32,
            device=x.device,
        )
        counters = zeroed_state(tiles, dtype=torch.int32, device=x.device)
    else:
        partial = counters = out
    _gemv_a16w8_kernel[(tiles, split_k)](
        x,
        weight,
        weight_scale,
        out,
        partial,
        counters,
        m,
        n,
        x.stride(0),
        out.stride(0),
        K=k,
        SPLIT_K=split_k,
        BLOCK_M=block_m,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        num_warps=_NUM_WARPS,
    )
    return out
