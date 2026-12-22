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
"""Bitwise tests for fused BF16 gate_up GEMM + SiLU*mul epilogue on gfx1250."""

from __future__ import annotations

import pytest
import torch
from utils import compiled_kernels, is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from tokenspeed_kernel.ops.activation import silu_and_mul  # noqa: E402
from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    mm,
    mm_kernel_name,
    mm_silu_and_mul,
    try_select_mm_silu_and_mul,
)
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (  # noqa: E402
    gluon_mm_a16w16_gfx1250,
    gluon_mm_a16w16_silu_and_mul_gfx1250,
    gluon_mm_a16w16_silu_and_mul_num_counters_gfx1250,
    gluon_wmma_dense_gemv_silu_and_mul_gfx1250,
    gluon_wmma_dense_gemv_silu_and_mul_num_counters_gfx1250,
    gluon_wmma_tdm_dense_gfx1250,
    gluon_wmma_tdm_dense_num_counters_gfx1250,
)


@pytest.mark.parametrize(
    "m,k,n",
    [
        (1, 4096, 2048),
        (2, 8192, 4096),
        (8, 8192, 4096),
        (8, 8192, 3072),
        (8, 8192, 7168),
        (16, 8192, 4096),
        (16, 8192, 7168),
        (8, 8192, 14336),
        (16, 8192, 14336),
        (32, 4096, 4096),
        (64, 8192, 4096),
        (128, 8192, 4096),
        (256, 8192, 4096),
    ],
)
def test_mm_silu_and_mul_bitwise_matches_served_mm_plus_silu(m: int, k: int, n: int):
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
        _wmma_tdm_dense_kernel,
        _wmma_tdm_dense_paired_silu_kernel,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.tdm_checks import check_tdm_read_barriers

    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(505 + m + k + n)
    A = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=g) * 0.1
    B = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=g) * 0.1

    # 1. Direct gluon_mm_a16w16_silu_and_mul_gfx1250 matches gluon_mm_a16w16_gfx1250.
    unfused_mm = silu_and_mul(gluon_mm_a16w16_gfx1250(A, B, torch.bfloat16))
    counters_mm = torch.zeros(
        gluon_mm_a16w16_silu_and_mul_num_counters_gfx1250(m, n, k),
        dtype=torch.int32,
        device=device,
    )
    fused_mm = gluon_mm_a16w16_silu_and_mul_gfx1250(A, B, counters_mm)
    assert torch.equal(fused_mm.view(torch.int16), unfused_mm.view(torch.int16))
    assert torch.equal(counters_mm, torch.zeros_like(counters_mm))

    # 2. Direct gluon_wmma_dense_gemv_silu_and_mul_gfx1250 matches dense gemv when eligible.
    if m <= 16 or (m <= 64 and n <= 8192):
        dense_counters = torch.zeros(
            gluon_wmma_tdm_dense_num_counters_gfx1250(m, n),
            dtype=torch.int32,
            device=device,
        )
        unfused_mv = silu_and_mul(
            gluon_wmma_tdm_dense_gfx1250(A, B, split_k=None, counters=dense_counters)
        )
        counters_mv = torch.zeros(
            gluon_wmma_dense_gemv_silu_and_mul_num_counters_gfx1250(m, n, k),
            dtype=torch.int32,
            device=device,
        )
        fused_mv = gluon_wmma_dense_gemv_silu_and_mul_gfx1250(A, B, counters_mv)
        assert torch.equal(fused_mv.view(torch.int16), unfused_mv.view(torch.int16))
        assert torch.equal(counters_mv, torch.zeros_like(counters_mv))

    # 3. Registry mm_silu_and_mul matches served mm(A, B) + silu_and_mul bit for bit.
    target = mm_kernel_name(A, B)
    selected = try_select_mm_silu_and_mul(A, B)
    if target in ("gluon_wmma_dense_gemv_gfx1250", "gluon_mm_a16w16_gfx1250"):
        from utils import assert_no_triton_compile

        assert selected is not None
        served_unfused = silu_and_mul(mm(A, B))
        via_registry = mm_silu_and_mul(A, B)
        assert torch.equal(
            via_registry.view(torch.int16), served_unfused.view(torch.int16)
        )
        with assert_no_triton_compile():
            via_registry_2 = mm_silu_and_mul(A, B)
        assert torch.equal(
            via_registry_2.view(torch.int16), served_unfused.view(torch.int16)
        )
    else:
        assert selected is None

    for fn in (_wmma_tdm_dense_kernel, _wmma_tdm_dense_paired_silu_kernel):
        for binary in compiled_kernels(fn):
            check_tdm_read_barriers(
                binary.asm["amdgcn"],
                num_warps=binary.metadata.num_warps,
                private_gemv_weights=False,
            )


def test_mm_kernel_name_batched_3d_activation():
    from tokenspeed_kernel.ops.gemm import (
        mm,
        mm_kernel_name,
        try_select_mm_silu_and_mul,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import DENSE_SILU_AND_MUL_GEMMS

    torch.manual_seed(7)
    a = torch.randn((2, 40, 4096), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((1024, 4096), dtype=torch.bfloat16, device="cuda")
    name = mm_kernel_name(a, b)
    assert name is not None
    assert name not in DENSE_SILU_AND_MUL_GEMMS
    assert try_select_mm_silu_and_mul(a, b) is None
    direct = mm(a, b, override=name)
    via_mm = mm(a, b)
    assert torch.equal(direct.view(torch.int16), via_mm.view(torch.int16))
