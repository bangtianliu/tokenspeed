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

"""Tests for fused DFlash2 grouped_conv prepare (order-class, <= 1 BF16 ulp)."""

import importlib.util
import os

import pytest
import torch
import torch.nn.functional as F


def _kernel_test_utils():
    kernel_test_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tokenspeed-kernel",
        "test",
    )
    spec = importlib.util.spec_from_file_location(
        "dflash2_conv_prepare_kernel_test_utils",
        os.path.join(kernel_test_dir, "utils.py"),
    )
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    ai = a.to(torch.bfloat16).view(torch.int16).to(torch.int32)
    bi = b.to(torch.bfloat16).view(torch.int16).to(torch.int32)
    ao = torch.where(ai < 0, -0x8000 - ai, ai)
    bo = torch.where(bi < 0, -0x8000 - bi, bi)
    return int((ao - bo).abs().max().item())


def _reference_prepare(
    x: torch.Tensor,
    proj_weight: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, hidden = x.shape
    taps = base.shape[0]
    num_groups = hidden // group_size
    coeff = (x @ proj_weight.T).reshape(rows, 2, taps, num_groups)
    delta0 = coeff[:, 0]
    blocks = x.view(rows, num_groups, group_size)
    base_g = base.view(taps, num_groups, group_size)
    out = (base_g[0].unsqueeze(0) + delta0[:, 0].unsqueeze(-1)).float() * blocks.float()
    pos = torch.arange(rows, device=x.device) & (block_size - 1)
    for tap in range(1, taps):
        shifted = F.pad(blocks, (0, 0, 0, 0, tap, 0))[:rows]
        w = (base_g[tap].unsqueeze(0) + delta0[:, tap].unsqueeze(-1)).float()
        out = out + w * shifted.float() * (pos >= tap).view(-1, 1, 1)
    return out.to(x.dtype).flatten(-2), coeff[:, 1]


@pytest.mark.parametrize("hidden", [4096, 8192])
@pytest.mark.parametrize("rows", [1, 2, 8, 16])
def test_dflash2_grouped_conv_prepare_cpu_block_k128_ulp_bound(hidden: int, rows: int):
    """CPU check of BLOCK_K=128 FP32-accumulated BF16-rounded K-reduction
    reordering vs torch matmul: <= 1 BF16 ulp on coeff_side1 and <= 2 BF16 ulp
    on convolved output."""
    g = torch.Generator().manual_seed(303 + hidden + rows)
    taps, group_size, block_size = 3, 128, 8
    num_groups = hidden // group_size
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, generator=g) * 0.1
    w = (
        torch.randn((2 * taps * num_groups, hidden), dtype=torch.bfloat16, generator=g)
        * 0.1
    )
    base = torch.randn((taps, hidden), dtype=torch.bfloat16, generator=g) * 0.1

    want_y, want_c1 = _reference_prepare(x, w, base, block_size, group_size)

    acc = torch.zeros((rows, 2 * taps * num_groups), dtype=torch.float32)
    for k0 in range(0, hidden, 128):
        acc = acc + torch.matmul(
            x[:, k0 : k0 + 128].float(), w[:, k0 : k0 + 128].float().T
        )
    coeff = acc.to(torch.bfloat16).reshape(rows, 2, taps, num_groups)
    delta0, got_c1 = coeff[:, 0], coeff[:, 1]
    blocks = x.view(rows, num_groups, group_size)
    base_g = base.view(taps, num_groups, group_size)
    out = (base_g[0].unsqueeze(0) + delta0[:, 0].unsqueeze(-1)).float() * blocks.float()
    pos = torch.arange(rows) & (block_size - 1)
    for tap in range(1, taps):
        shifted = F.pad(blocks, (0, 0, 0, 0, tap, 0))[:rows]
        wt = (base_g[tap].unsqueeze(0) + delta0[:, tap].unsqueeze(-1)).float()
        out = out + wt * shifted.float() * (pos >= tap).view(-1, 1, 1)
    got_y = out.to(torch.bfloat16).flatten(-2)

    # Away from near-zero cancellation (|v| >= 1e-2), every entry is within
    # 1 BF16 ULP; near zero, absolute difference is bounded by FP32 rounding.
    torch.testing.assert_close(got_c1, want_c1, rtol=1e-2, atol=1e-4)
    torch.testing.assert_close(got_y, want_y, rtol=1e-2, atol=2e-4)
    nz_c1 = want_c1.abs() >= 1e-2
    assert _bf16_ulp_diff(got_c1[nz_c1], want_c1[nz_c1]) <= 1
    nz_y = want_y.abs() >= 1e-2
    assert _bf16_ulp_diff(got_y[nz_y], want_y[nz_y]) <= 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP GPU")
@pytest.mark.parametrize("hidden", [4096, 8192])
def test_dflash2_grouped_conv_prepare_gpu_matches_reference_no_recompile(
    hidden: int,
):
    from tokenspeed_kernel.ops.conv import dflash2_grouped_conv_prepare
    from tokenspeed_kernel.ops.conv._triton.grouped import (
        _grouped_conv_prepare_kernel,
    )

    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(404 + hidden)
    taps, group_size, block_size = 3, 128, 8
    num_groups = hidden // group_size
    w = (
        torch.randn(
            (2 * taps * num_groups, hidden),
            dtype=torch.bfloat16,
            device=device,
            generator=g,
        )
        * 0.1
    )
    base = (
        torch.randn((taps, hidden), dtype=torch.bfloat16, device=device, generator=g)
        * 0.1
    )

    def check(rows: int):
        x = (
            torch.randn(
                (rows, hidden), dtype=torch.bfloat16, device=device, generator=g
            )
            * 0.1
        )
        got_y, got_c1 = dflash2_grouped_conv_prepare(x, w, base, block_size, group_size)
        want_y, want_c1 = _reference_prepare(x, w, base, block_size, group_size)
        torch.testing.assert_close(got_c1, want_c1, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(got_y, want_y, rtol=1e-2, atol=2e-2)

    check(8)
    with _kernel_test_utils().assert_no_triton_compile(_grouped_conv_prepare_kernel):
        for rows in (1, 3, 8, 12, 16):
            check(rows)
