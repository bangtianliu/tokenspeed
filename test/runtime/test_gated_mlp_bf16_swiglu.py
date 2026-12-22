# Copyright (c) 2026 LightSeek
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import types
from unittest.mock import patch

import pytest
import torch
from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo

from tokenspeed.runtime.layers.activation import SiluAndMul
from tokenspeed.runtime.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.mlp import GatedMLP, GatedMLPFusion
from tokenspeed.runtime.utils.env import global_server_args_dict


def _platform_info(*, is_cdna5: bool) -> PlatformInfo:
    return PlatformInfo(
        vendor="amd",
        arch_version=ArchVersion(12, 5) if is_cdna5 else ArchVersion(9, 5),
        device_name="gfx1250" if is_cdna5 else "gfx950",
        device_count=1,
        total_memory=1,
        memory_bandwidth=1,
        sm_count=1,
        max_threads_per_sm=1024,
        max_shared_memory_per_sm=65536,
    )


def _build_gated_mlp(
    *,
    input_size: int,
    intermediate_size: int,
    bias: bool,
    dtype: torch.dtype,
    tp_size: int,
    tp_rank: int,
    fusions: tuple[GatedMLPFusion, ...] = (GatedMLPFusion.BF16_GEMM_SWIGLU,),
) -> GatedMLP:
    tp_group = tuple(range(tp_size))
    gate_up = MergedColumnParallelLinear(
        input_size=input_size,
        output_sizes=[intermediate_size, intermediate_size],
        bias=bias,
        params_dtype=dtype,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_group=tp_group,
    )
    down = RowParallelLinear(
        input_size=intermediate_size,
        output_size=input_size,
        bias=False,
        reduce_results=False,
        params_dtype=dtype,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_group=tp_group,
    )
    return GatedMLP(
        gate_up_proj=gate_up,
        down_proj=down,
        activation=SiluAndMul(),
        fusions=fusions,
    )


@pytest.mark.parametrize(
    (
        "input_size",
        "intermediate_size",
        "bias",
        "dtype",
        "is_cdna5",
        "tp_size",
        "tp_rank",
        "numerics",
        "override",
        "expected",
    ),
    [
        # Drafter TP1 & TP8 served layouts on gfx1250 -> BF16_GEMM_SWIGLU
        (
            8192,
            4096,
            False,
            torch.bfloat16,
            True,
            1,
            0,
            "default",
            None,
            GatedMLPFusion.BF16_GEMM_SWIGLU,
        ),
        (
            8192,
            3072,
            False,
            torch.bfloat16,
            True,
            1,
            0,
            "default",
            None,
            GatedMLPFusion.BF16_GEMM_SWIGLU,
        ),
        (
            8192,
            16384,
            False,
            torch.bfloat16,
            True,
            8,
            3,
            "default",
            None,
            GatedMLPFusion.BF16_GEMM_SWIGLU,
        ),
        (
            8192,
            12288,
            False,
            torch.bfloat16,
            True,
            8,
            3,
            "default",
            None,
            GatedMLPFusion.BF16_GEMM_SWIGLU,
        ),
        # Unsupported cases -> NONE
        (
            8192,
            4096,
            True,
            torch.bfloat16,
            True,
            1,
            0,
            "default",
            None,
            GatedMLPFusion.NONE,
        ),
        (
            100,
            4096,
            False,
            torch.bfloat16,
            True,
            1,
            0,
            "default",
            None,
            GatedMLPFusion.NONE,
        ),
        (
            8192,
            100,
            False,
            torch.bfloat16,
            True,
            1,
            0,
            "default",
            None,
            GatedMLPFusion.NONE,
        ),
        (
            8192,
            4096,
            False,
            torch.float16,
            True,
            1,
            0,
            "default",
            None,
            GatedMLPFusion.NONE,
        ),
        (
            8192,
            4096,
            False,
            torch.bfloat16,
            False,
            1,
            0,
            "default",
            None,
            GatedMLPFusion.NONE,
        ),
        (
            8192,
            4096,
            False,
            torch.bfloat16,
            True,
            8,
            3,
            "rl-bitwise",
            None,
            GatedMLPFusion.NONE,
        ),
        (
            8192,
            4096,
            False,
            torch.bfloat16,
            True,
            8,
            3,
            "default",
            "triton",
            GatedMLPFusion.NONE,
        ),
    ],
)
def test_gated_mlp_bf16_gemm_swiglu_selection_on_cpu(
    monkeypatch,
    input_size: int,
    intermediate_size: int,
    bias: bool,
    dtype: torch.dtype,
    is_cdna5: bool,
    tp_size: int,
    tp_rank: int,
    numerics: str,
    override: str | None,
    expected: GatedMLPFusion,
) -> None:
    monkeypatch.setitem(global_server_args_dict, "numerics", numerics)
    monkeypatch.setattr(Platform, "_instance", _platform_info(is_cdna5=is_cdna5))
    from tokenspeed_kernel.ops.gemm import has_mm_silu_and_mul_kernel

    if expected is GatedMLPFusion.BF16_GEMM_SWIGLU and not has_mm_silu_and_mul_kernel(
        2 * (intermediate_size // tp_size), input_size, dtype
    ):
        pytest.skip(
            "mm_silu_and_mul kernel is only registered when imported on gfx1250"
        )
    with (
        patch(
            "tokenspeed.runtime.layers.dense.unquant.resolve_kernel_override",
            return_value=override,
        ),
        patch(
            "tokenspeed.runtime.layers.dense.unquant.plan_dense_gemm",
            return_value=object(),
        ),
    ):
        mlp = _build_gated_mlp(
            input_size=input_size,
            intermediate_size=intermediate_size,
            bias=bias,
            dtype=dtype,
            tp_size=tp_size,
            tp_rank=tp_rank,
        )
    assert mlp.fusion is expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("intermediate_size", [1536, 2048])
def test_gated_mlp_bf16_swiglu_bitwise_matches_regular_path_on_gpu(
    m: int,
    intermediate_size: int,
) -> None:
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna5:
        pytest.skip("requires gfx1250")
    device = torch.device("cuda")
    torch.manual_seed(2026 + m + intermediate_size)
    fused_mlp = _build_gated_mlp(
        input_size=8192,
        intermediate_size=intermediate_size,
        bias=False,
        dtype=torch.bfloat16,
        tp_size=1,
        tp_rank=0,
        fusions=(GatedMLPFusion.BF16_GEMM_SWIGLU,),
    ).to(device)
    regular_mlp = _build_gated_mlp(
        input_size=8192,
        intermediate_size=intermediate_size,
        bias=False,
        dtype=torch.bfloat16,
        tp_size=1,
        tp_rank=0,
        fusions=(),
    ).to(device)
    with torch.no_grad():
        fused_mlp.gate_up_proj.weight.normal_(0.0, 0.02)
        fused_mlp.down_proj.weight.normal_(0.0, 0.02)
        regular_mlp.gate_up_proj.weight.copy_(fused_mlp.gate_up_proj.weight)
        regular_mlp.down_proj.weight.copy_(fused_mlp.down_proj.weight)
    assert fused_mlp.fusion is GatedMLPFusion.BF16_GEMM_SWIGLU
    x = torch.randn((m, 8192), dtype=torch.bfloat16, device=device)
    got = fused_mlp(x)
    want = regular_mlp(x)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
