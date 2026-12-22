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

"""DFlash2's grouped dynamic depthwise convolution over flat blocks.

``y[t, j, k] = sum_i (base[i, j, k] + delta[t, i, j]) * x[t - i, j, k]``
for taps ``i`` with ``(t mod block_size) >= i``: rows are packed blocks of
``block_size`` tokens and a tap never reaches across a block boundary. The
tap mask follows from the row index alone, so the kernel derives it from
``program_id`` instead of materializing positions, coefficients or a padded
shift of the input.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = ["dflash2_grouped_conv", "dflash2_grouped_conv_prepare"]


@triton.jit
def _grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    y_ptr,
    x_stride_row,
    y_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    num_channels,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < num_channels
    groups = offs // GROUP_SIZE
    position = row % BLOCK_SIZE

    delta_row = delta_ptr + row * delta_stride_row
    acc = (
        tl.load(base_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        + tl.load(delta_row + groups, mask=mask, other=0.0).to(tl.float32)
    ) * tl.load(x_ptr + row * x_stride_row + offs, mask=mask, other=0.0).to(tl.float32)
    for tap in tl.static_range(1, TAPS):
        if position >= tap:
            coefficient = tl.load(
                base_ptr + tap * base_stride_tap + offs, mask=mask, other=0.0
            ).to(tl.float32) + tl.load(
                delta_row + tap * delta_stride_tap + groups, mask=mask, other=0.0
            ).to(
                tl.float32
            )
            acc += coefficient * tl.load(
                x_ptr + (row - tap) * x_stride_row + offs, mask=mask, other=0.0
            ).to(tl.float32)
    tl.store(
        y_ptr + row * y_stride_row + offs, acc.to(y_ptr.dtype.element_ty), mask=mask
    )


def dflash2_grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Convolve packed blocks with per-row, per-group dynamic coefficients.

    Args:
        x: Input rows ``[T, C]`` packed as ``T // block_size`` blocks, with
            ``stride(-1) == 1``.
        delta: Per-row coefficient offsets ``[T, taps, num_groups]``; any
            strides, so a slice of the projection output works uncopied.
        base: Static per-channel taps ``[taps, C]`` with ``stride(-1) == 1``.
        block_size: Tokens per block; taps never cross a block boundary.
        group_size: Channels sharing one ``delta`` entry;
            ``C == num_groups * group_size``.

    Returns:
        ``[T, C]`` with the same dtype and layout as ``x``.

    Raises:
        ValueError: The operands are not the shape, layout or device the
            kernel indexes with.
    """
    if x.ndim != 2 or delta.ndim != 3 or base.ndim != 2:
        raise ValueError(
            f"expected x [T, C], delta [T, taps, groups], base [taps, C]; got "
            f"{tuple(x.shape)}, {tuple(delta.shape)}, {tuple(base.shape)}"
        )
    num_rows, num_channels = x.shape
    taps = base.shape[0]
    if delta.shape[0] != num_rows or delta.shape[1] != taps:
        raise ValueError(
            f"delta {tuple(delta.shape)} must be [{num_rows}, {taps}, groups]"
        )
    if base.shape[1] != num_channels:
        raise ValueError(f"base {tuple(base.shape)} must be [{taps}, {num_channels}]")
    if delta.shape[2] * group_size != num_channels:
        raise ValueError(
            f"{delta.shape[2]} groups of {group_size} do not cover {num_channels} "
            "channels"
        )
    if not 1 <= taps <= block_size:
        raise ValueError(f"taps must be in [1, block_size={block_size}], got {taps}")
    if x.stride(1) != 1 or base.stride(1) != 1:
        raise ValueError("x and base rows must be contiguous")
    if not (x.is_cuda and delta.is_cuda and base.is_cuda):
        raise ValueError("dflash2_grouped_conv requires CUDA tensors")

    y = torch.empty_like(x)
    if num_rows == 0:
        return y

    block_c = min(1024, triton.next_power_of_2(num_channels))
    _grouped_conv_kernel[(num_rows, triton.cdiv(num_channels, block_c))](
        x,
        delta,
        base,
        y,
        x.stride(0),
        y.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        num_channels,
        BLOCK_SIZE=block_size,
        GROUP_SIZE=group_size,
        TAPS=taps,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return y


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "x_stride_row",
        "w_stride_row",
        "base_stride_tap",
        "y_stride_row",
    ]
)
def _grouped_conv_prepare_kernel(
    x_ptr,
    w_ptr,
    base_ptr,
    y_ptr,
    coeff1_ptr,
    num_rows,
    x_stride_row,
    w_stride_row,
    base_stride_tap,
    y_stride_row,
    NUM_CHANNELS: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused kernel_projection + side-0 grouped dynamic depthwise conv."""
    block_idx = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)

    r_local = tl.arange(0, BLOCK_M)
    r_abs = block_idx * BLOCK_SIZE + r_local.to(tl.int64)
    r_mask = (r_local < BLOCK_SIZE) & (r_abs < num_rows)

    n_idx = tl.arange(0, BLOCK_N)
    n_mask = n_idx < (2 * TAPS)
    w_rows = n_idx.to(tl.int64) * NUM_GROUPS + g

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, NUM_CHANNELS, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < NUM_CHANNELS
        x_tile = tl.load(
            x_ptr + r_abs[:, None] * x_stride_row + k_offs[None, :],
            mask=r_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w_tile = tl.load(
            w_ptr + w_rows[:, None] * w_stride_row + k_offs[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(x_tile, tl.trans(w_tile), acc)

    coeff_bf16 = acc.to(tl.bfloat16)

    t_offs = tl.arange(0, BLOCK_N)
    is_side1 = (t_offs >= TAPS) & (t_offs < 2 * TAPS)
    side1_tap = (t_offs - TAPS).to(tl.int64)
    coeff1_offs = (
        r_abs[:, None] * (TAPS * NUM_GROUPS) + side1_tap[None, :] * NUM_GROUPS + g
    )
    tl.store(
        coeff1_ptr + coeff1_offs,
        coeff_bf16,
        mask=r_mask[:, None] & is_side1[None, :],
    )

    c_offs = g * GROUP_SIZE + tl.arange(0, GROUP_SIZE).to(tl.int64)
    out = tl.zeros((BLOCK_M, GROUP_SIZE), dtype=tl.float32)
    for tap in tl.static_range(TAPS):
        d_tap = tl.sum(
            tl.where(n_idx[None, :] == tap, coeff_bf16.to(tl.float32), 0.0), axis=1
        )
        base_tap = tl.load(
            base_ptr + tap * base_stride_tap + c_offs
        ).to(tl.float32)
        src_row = tl.maximum(r_abs - tap, 0)
        valid_tap = r_mask & (r_local >= tap)
        x_tap = tl.load(
            x_ptr + src_row[:, None] * x_stride_row + c_offs[None, :],
            mask=valid_tap[:, None],
            other=0.0,
        ).to(tl.float32)
        out += (base_tap[None, :] + d_tap[:, None]) * x_tap

    tl.store(
        y_ptr + r_abs[:, None] * y_stride_row + c_offs[None, :],
        out.to(x_ptr.dtype.element_ty),
        mask=r_mask[:, None],
    )


def dflash2_grouped_conv_prepare(
    x: torch.Tensor,
    proj_weight: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``DFlashGroupedConv.prepare``: projects ``x @ proj_weight.T`` and
    applies the side-0 grouped depthwise conv in one launch.

    Summation-order class: the FP32 K-reduction along ``C`` uses Triton
    ``tl.dot`` ``BLOCK_K=128`` WMMA accumulation order instead of the
    standalone dense GEMM's split-K order (<= 1 BF16 ulp on coefficients).

    Args:
        x: Contiguous-row BF16 ``[T, C]`` input packed as ``block_size``-token blocks.
        proj_weight: Contiguous-row BF16 ``[2 * taps * num_groups, C]`` projection weight.
        base: Contiguous-row BF16 ``[taps, C]`` side-0 static tap weights.
        block_size: Tokens per block (power of 2, ``>= taps``).
        group_size: Channels per group (power of 2, divides ``C``).

    Returns:
        ``(y, coeff_side1)`` where ``y`` is ``[T, C]`` BF16 convolved output
        and ``coeff_side1`` is ``[T, taps, num_groups]`` BF16 for ``finish``.
    """
    if x.ndim != 2 or proj_weight.ndim != 2 or base.ndim != 2:
        raise ValueError(
            f"expected x [T, C], proj_weight [2*taps*G, C], base [taps, C]; got "
            f"{tuple(x.shape)}, {tuple(proj_weight.shape)}, {tuple(base.shape)}"
        )
    num_rows, num_channels = x.shape
    taps = base.shape[0]
    num_groups = num_channels // group_size
    if num_groups * group_size != num_channels:
        raise ValueError(f"group_size={group_size} does not divide C={num_channels}")
    if proj_weight.shape != (2 * taps * num_groups, num_channels):
        raise ValueError(
            f"proj_weight {tuple(proj_weight.shape)} must be "
            f"{(2 * taps * num_groups, num_channels)}"
        )
    if base.shape[1] != num_channels:
        raise ValueError(f"base {tuple(base.shape)} must be [{taps}, {num_channels}]")
    if not (x.stride(1) == 1 and proj_weight.stride(1) == 1 and base.stride(1) == 1):
        raise ValueError("x, proj_weight, and base rows must be contiguous")
    if not (x.is_cuda and proj_weight.is_cuda and base.is_cuda):
        raise ValueError("dflash2_grouped_conv_prepare requires CUDA tensors")

    y = torch.empty_like(x)
    coeff1 = torch.empty(
        (num_rows, taps, num_groups), dtype=x.dtype, device=x.device
    )
    if num_rows == 0:
        return y, coeff1

    num_blocks = triton.cdiv(num_rows, block_size)
    block_m = max(16, triton.next_power_of_2(block_size))
    block_n = max(16, triton.next_power_of_2(2 * taps))
    block_k = 128 if num_channels >= 128 else max(16, triton.next_power_of_2(num_channels))
    _grouped_conv_prepare_kernel[(num_blocks, num_groups)](
        x,
        proj_weight,
        base,
        y,
        coeff1,
        num_rows,
        x.stride(0),
        proj_weight.stride(0),
        base.stride(0),
        y.stride(0),
        NUM_CHANNELS=num_channels,
        NUM_GROUPS=num_groups,
        GROUP_SIZE=group_size,
        BLOCK_SIZE=block_size,
        TAPS=taps,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return y, coeff1
