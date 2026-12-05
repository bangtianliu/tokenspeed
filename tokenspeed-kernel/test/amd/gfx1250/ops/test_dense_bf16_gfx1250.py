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

"""Dense decode split-K and TDM tail regression coverage."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
    _dense_num_buffers,
    _use_wide_split_tiles,
    _wmma_tdm_dense_kernel,
    gluon_wmma_tdm_dense_gfx1250,
    gluon_wmma_tdm_dense_num_counters_gfx1250,
    gluon_wmma_tdm_kda_qkvfab_gfx1250,
)


def _counters(m: int, n: int) -> torch.Tensor:
    """Zeroed split-K arrival counters for an ``m x n`` projection."""
    return torch.zeros(
        gluon_wmma_tdm_dense_num_counters_gfx1250(m, n),
        device="cuda",
        dtype=torch.int32,
    )


# 16- and 64-row tiles store the strided output both directly and through the
# split-K reduction. Every split appears; 8 leaves four K tiles per split, which
# also caps the TDM ring at four. Selection (None) picks 1 for 16 x 7168 and 4
# for 64 x 128.
@pytest.mark.parametrize(
    "m,n,split_k",
    [
        pytest.param(m, n, split_k, id=f"{m}-{n}-{split_k}")
        for m, n, split_k in (
            (1, 80, 1),
            (1, 80, 8),
            (16, 7168, None),
            (16, 7168, 2),
            (17, 128, 1),
            (17, 128, 4),
            (64, 128, 2),
            (64, 128, None),
        )
    ],
)
@pytest.mark.parametrize("fused_reduce", [False, True])
def test_dense_split_k_strided_output_and_replay(split_k, m, n, fused_reduce):
    torch.manual_seed(1250)
    k = 8192
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    storage = torch.full((m, n + 16), float("nan"), device="cuda", dtype=a.dtype)
    out = storage[:, :n]
    counters = _counters(m, n) if fused_reduce else None
    result = gluon_wmma_tdm_dense_gfx1250(
        a, b, out=out, split_k=split_k, counters=counters
    )
    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out, a @ b.T, atol=1e-2, rtol=1e-2)
    assert torch.isnan(storage[:, n:]).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gluon_wmma_tdm_dense_gfx1250(a, b, out=out, split_k=split_k, counters=counters)
    # Replays reuse the counters the last split of each tile rearmed.
    for _ in range(2):
        a.copy_(torch.randn_like(a) / k**0.5)
        graph.replay()
        torch.testing.assert_close(out, a @ b.T, atol=1e-2, rtol=1e-2)
    assert torch.isnan(storage[:, n:]).all()
    if counters is not None:
        assert torch.count_nonzero(counters).item() == 0


@pytest.mark.parametrize("fused_reduce", [False, True])
def test_dense_split_k_reduction_multiple_tiles(fused_reduce):
    """Cover three reducer tiles, including a masked 16-column tail."""
    torch.manual_seed(1250)
    m, n, k = 2, 1040, 1024
    a_cpu = torch.randn(m, k, dtype=torch.bfloat16) / k**0.5
    b_cpu = torch.randn(n, k, dtype=torch.bfloat16)
    a, b = a_cpu.to("cuda"), b_cpu.to("cuda")
    storage = torch.full((m, n + 16), float("nan"), dtype=a.dtype).to("cuda")
    out = storage[:, :n]
    actual = gluon_wmma_tdm_dense_gfx1250(
        a, b, out=out, split_k=2, counters=_counters(m, n) if fused_reduce else None
    )
    assert actual.data_ptr() == out.data_ptr()
    expected = (a_cpu.float() @ b_cpu.float().T).to(torch.bfloat16)
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-2, rtol=1e-2)
    assert torch.isnan(storage.cpu()[:, n:]).all()


@pytest.mark.parametrize(
    "m,n,k",
    [
        # Muse Spark TP4 pre-expert and QKVG projections (64-column K-split
        # tiles), and a 64-row tile with a masked column tail.
        (8, 4096, 8192),
        (16, 4608, 8192),
        (40, 1040, 4096),
    ],
)
def test_dense_fused_split_k_reduction_matches_separate_launch(m, n, k):
    """The last split's in-launch reduction sums the partials in split order,
    exactly like the separate reduction, and leaves every counter at zero."""
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    counters = _counters(m, n)
    separate = gluon_wmma_tdm_dense_gfx1250(a, b, split_k=4, counters=None)
    for _ in range(3):
        fused = gluon_wmma_tdm_dense_gfx1250(a, b, split_k=4, counters=counters)
        torch.cuda.synchronize()
        assert torch.equal(fused, separate)
        assert torch.count_nonzero(counters).item() == 0


def test_dense_split_k_rejects_short_counters():
    a = torch.randn(8, 8192, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 8192, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="int32 counters"):
        gluon_wmma_tdm_dense_gfx1250(
            a, b, split_k=4, counters=torch.zeros(3, device="cuda", dtype=torch.int32)
        )


def test_dense_buffers_fit_k_and_shared_lds():
    tile = dict(block_m=16, block_n=16, block_k=256)
    # Two programs per CU still fit eight 16 x 16 stages.
    assert _dense_num_buffers(8, 28, 393, **tile) == 8
    assert _dense_num_buffers(8, 3, 224, **tile) == 3
    # Two resident 16 x 32 programs share LDS; one 64 x 32 program fills it.
    assert _dense_num_buffers(8, 28, 640, block_m=16, block_n=32, block_k=256) == 6
    assert _dense_num_buffers(8, 28, 224, block_m=64, block_n=32, block_k=256) == 6


@pytest.mark.parametrize("k", [128, 256, 384])
def test_dense_short_k_drains_tdm(k):
    torch.manual_seed(k)
    a = torch.randn(2, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(64, k, device="cuda", dtype=torch.bfloat16)
    expected = a @ b.T
    for _ in range(3):
        actual = gluon_wmma_tdm_dense_gfx1250(a, b, split_k=1, counters=None)
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "n,k,wide",
    [
        # Muse Spark TP4 projections: K-split 64-column tiles.
        (4608, 8192, True),
        (4096, 8192, True),
        (2048, 8192, True),
        (1152, 8192, True),
        # Wide N fills the CUs with 32-column tiles.
        (8192, 4096, False),
        (1024, 2048, False),
        # Shorter K loses more to the split than the panel saves.
        (4096, 4096, False),
        (2048, 7168, False),
    ],
)
def test_dense_narrow_long_k_decode_rows_match_and_reuse_compilation(n, k, wide):
    assert _use_wide_split_tiles(n, k) == wide
    torch.manual_seed(n + k)
    a = torch.randn(16, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    counters = _counters(16, n)
    gluon_wmma_tdm_dense_gfx1250(a[:2], b, split_k=None, counters=counters)
    with assert_no_triton_compile(_wmma_tdm_dense_kernel):
        for rows in (1, 8, 16):
            actual = gluon_wmma_tdm_dense_gfx1250(
                a[:rows], b, split_k=None, counters=counters
            )
            torch.testing.assert_close(actual, a[:rows] @ b.T, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("n,k", [(32320, 5120), (38720, 4096)])
def test_dense_vocab_shard_rows_match_and_reuse_compilation(n, k):
    # DeepSeek V4.1 TP4 (one wave) and GLM-5.3-Flash TP4 LM-head shards.
    torch.manual_seed(n)
    a = torch.randn(16, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    counters = _counters(16, n)
    gluon_wmma_tdm_dense_gfx1250(a[:2], b, split_k=None, counters=counters)
    with assert_no_triton_compile(_wmma_tdm_dense_kernel):
        for rows in (1, 5, 16):
            actual = gluon_wmma_tdm_dense_gfx1250(
                a[:rows], b, split_k=None, counters=counters
            )
            torch.testing.assert_close(actual, a[:rows] @ b.T, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("kda", [False, True])
def test_dense_batch_sizes_reuse_compilation(kda):
    k, n = (7168, 6288) if kda else (1024, 128)
    torch.manual_seed(1250)
    a = torch.randn(64, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)

    def project(rows):
        if kda:
            return gluon_wmma_tdm_kda_qkvfab_gfx1250(a[:rows], b)
        return gluon_wmma_tdm_dense_gfx1250(
            a[:rows], b, split_k=2, counters=_counters(rows, n)
        )

    # One binary per row tile serves every batch: a 16-row chunk, and for
    # the dense projection a 32- and a 64-row tile, for the KDA one a 64-row.
    project(2)
    project(24)
    project(40)
    with assert_no_triton_compile(_wmma_tdm_dense_kernel):
        for rows in (1, 4, 8, 16, 17, 32, 33, 64):
            actual = project(rows)
            torch.testing.assert_close(actual, a[:rows] @ b.T, atol=1e-2, rtol=1e-2)
