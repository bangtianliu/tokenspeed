# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import importlib.util
import os

import pytest
import torch


def _kernel_test_utils():
    kernel_test_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tokenspeed-kernel",
        "test",
    )
    spec = importlib.util.spec_from_file_location(
        "dflash2_score_edges_kernel_test_utils",
        os.path.join(kernel_test_dir, "utils.py"),
    )
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


def _reference(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    top_k = candidate_ids.shape[-1]
    successors = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], successors
    )


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Max ULP distance between two BF16 tensors (handling sign-magnitude)."""
    ai = a.to(torch.bfloat16).view(torch.int16).to(torch.int32)
    bi = b.to(torch.bfloat16).view(torch.int16).to(torch.int32)
    # Convert IEEE sign-magnitude to ordered int32.
    ao = torch.where(ai < 0, -0x8000 - ai, ai)
    bo = torch.where(bi < 0, -0x8000 - bi, bi)
    return int((ao - bo).abs().max().item())


@pytest.mark.parametrize("rank", [64, 128, 256])
@pytest.mark.parametrize("top_k", [16, 32])
def test_dflash2_score_edges_cpu_block_r64_ulp_bound(rank: int, top_k: int):
    """CPU check of the exact BLOCK_R=64 FP32-accumulated BF16-rounded
    reordering vs torch.einsum: bounded to <= 1 BF16 ulp on edge scores."""
    g = torch.Generator().manual_seed(202 + rank + top_k)
    vocab, bs, steps = 256, 2, 7
    pred_table = torch.randn((vocab, rank), dtype=torch.bfloat16, generator=g)
    succ_table = torch.randn((vocab, rank), dtype=torch.bfloat16, generator=g)
    cand_ids = torch.randint(
        0, vocab, (bs, steps, top_k), dtype=torch.int64, generator=g
    )
    unary = torch.randn((bs, steps, top_k), dtype=torch.float32, generator=g)
    hidden = torch.randn((bs, steps, rank), dtype=torch.bfloat16, generator=g)
    anchor = torch.randint(0, vocab, (bs,), dtype=torch.int64, generator=g)

    want = _reference(pred_table, succ_table, cand_ids, unary, hidden, anchor)

    # Emulate _dflash2_score_edges_kernel's exact BLOCK_R=64 accumulation order.
    succ = succ_table[cand_ids]
    pred_ids = torch.cat(
        (anchor[:, None, None].expand(-1, 1, top_k), cand_ids[:, :-1]), dim=1
    )
    pred = pred_table[pred_ids]
    ph = (pred.float() * hidden[:, :, None].float()).to(torch.bfloat16)
    acc = torch.zeros((bs, steps, top_k, top_k), dtype=torch.float32)
    for r0 in range(0, rank, 64):
        acc = acc + torch.matmul(
            ph[..., r0 : r0 + 64].float(),
            succ[..., r0 : r0 + 64].float().transpose(-1, -2),
        )
    got = unary[:, :, None] + acc.to(torch.bfloat16).float()
    assert _bf16_ulp_diff(got, want) <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP GPU")
@pytest.mark.parametrize("rank", [64, 128, 256])
@pytest.mark.parametrize("top_k", [16, 32])
def test_dflash2_score_edges_matches_reference_without_recompile(rank: int, top_k: int):
    from tokenspeed_kernel.ops.sampling.triton.spec_path import (
        _dflash2_score_edges_kernel,
        dflash2_score_edges,
    )

    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(101 + rank + top_k)
    vocab = 512
    pred_table = torch.randn(
        (vocab, rank), dtype=torch.bfloat16, device=device, generator=g
    )
    succ_table = torch.randn(
        (vocab, rank), dtype=torch.bfloat16, device=device, generator=g
    )

    def run_and_check(bs: int, steps: int):
        cand_ids = torch.randint(
            0, vocab, (bs, steps, top_k), dtype=torch.int64, device=device, generator=g
        )
        unary = torch.randn(
            (bs, steps, top_k), dtype=torch.float32, device=device, generator=g
        )
        hidden = torch.randn(
            (bs, steps, rank), dtype=torch.bfloat16, device=device, generator=g
        )
        anchor = torch.randint(
            0, vocab, (bs,), dtype=torch.int64, device=device, generator=g
        )
        got = dflash2_score_edges(
            pred_table, succ_table, cand_ids, unary, hidden, anchor
        )
        want = _reference(pred_table, succ_table, cand_ids, unary, hidden, anchor)
        assert got.dtype == want.dtype
        # Summation-order class: BF16 einsum output rounds within 1 BF16 ulp.
        torch.testing.assert_close(got, want, rtol=1e-2, atol=2e-2)

    run_and_check(1, 7)
    with _kernel_test_utils().assert_no_triton_compile(_dflash2_score_edges_kernel):
        for bs, steps in ((1, 7), (4, 7), (2, 15), (8, 3)):
            run_and_check(bs, steps)
