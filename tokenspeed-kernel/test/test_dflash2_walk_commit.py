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

"""bitwise equality & no-recompile for fused dflash2_sample_path + commit."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.metadata import commit_draft_candidates
from tokenspeed_kernel.ops.sampling.triton.spec_path import (
    _dflash2_sample_path_kernel,
    dflash2_sample_path,
)


def _make_walk_fixture(bs: int, *, sampled: bool, seed: int, device: str = "cuda"):
    num_steps = 7
    top_k = 16
    pool_size = bs + 6
    vocab_size = 202048
    gen = torch.Generator(device="cpu").manual_seed(seed)

    candidate_ids = torch.randint(
        -2, vocab_size + 5, (bs, num_steps, top_k), generator=gen, dtype=torch.int32
    ).to(device)
    scores = torch.randn(
        (bs, num_steps, top_k, top_k), generator=gen, dtype=torch.float32
    ).to(device)
    anchor_token_ids = torch.randint(
        -1, vocab_size + 3, (bs,), generator=gen, dtype=torch.int32
    ).to(device)
    req_pool_indices = (
        torch.zeros((bs,), dtype=torch.int64, device=device)
        if not sampled
        else (torch.arange(1, bs + 1, dtype=torch.int64, device=device))
    )
    table_rows = (
        torch.arange(bs, dtype=torch.int64, device=device)
        if not sampled
        else req_pool_indices.clone()
    )
    commit_slots = (torch.randperm(bs, generator=gen, dtype=torch.int64) + 1).to(device)

    temperature = torch.full(
        (pool_size,), 0.8 if sampled else 0.0, dtype=torch.float32, device=device
    )
    top_k_pool = torch.full(
        (pool_size,), top_k if sampled else 1, dtype=torch.int32, device=device
    )
    top_p_pool = torch.full((pool_size,), 1.0, dtype=torch.float32, device=device)
    seed_pool = torch.arange(pool_size, dtype=torch.int64, device=device) + 42
    valid_cache_lengths = torch.full(
        (pool_size,), 128, dtype=torch.int32, device=device
    )
    valid_cache_lengths[0] = 0

    return dict(
        candidate_ids=candidate_ids,
        scores=scores,
        anchor_token_ids=anchor_token_ids,
        req_pool_indices=req_pool_indices,
        table_rows=table_rows,
        commit_slots=commit_slots,
        temperature=temperature,
        top_k_pool=top_k_pool,
        top_p_pool=top_p_pool,
        seed_pool=seed_pool,
        valid_cache_lengths=valid_cache_lengths,
        pool_size=pool_size,
        num_steps=num_steps,
        top_k=top_k,
        vocab_size=vocab_size,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("bs", [1, 2, 8, 16])
@pytest.mark.parametrize("sampled", [False, True])
def test_walk_commit_bitwise_matches_unfused_gpu(bs: int, sampled: bool):
    fx = _make_walk_fixture(bs, sampled=sampled, seed=600 + bs + int(sampled))
    pool_size = fx["pool_size"]
    num_steps = fx["num_steps"]
    top_k = fx["top_k"]
    vocab_size = fx["vocab_size"]

    # --- Unfused: dflash2_sample_path + commit_draft_candidates ---
    ref_tokens = torch.empty((bs, num_steps + 1), dtype=torch.int32, device="cuda")
    ref_q = torch.zeros(
        (pool_size, num_steps, top_k), dtype=torch.float32, device="cuda"
    )
    ref_q_ids = torch.zeros(
        (pool_size, num_steps, top_k), dtype=torch.int32, device="cuda"
    )
    ref_pos = torch.zeros((pool_size, num_steps + 1), dtype=torch.int32, device="cuda")
    ref_slot = torch.zeros((pool_size, num_steps + 1), dtype=torch.int32, device="cuda")
    ref_fmap = torch.full(
        (pool_size, num_steps + 1), -9, dtype=torch.int32, device="cuda"
    )
    ref_ready = torch.zeros((pool_size,), dtype=torch.bool, device="cuda")

    dflash2_sample_path(
        fx["candidate_ids"],
        fx["scores"],
        fx["anchor_token_ids"],
        fx["req_pool_indices"],
        fx["temperature"],
        fx["top_k_pool"],
        fx["top_p_pool"],
        fx["seed_pool"],
        fx["valid_cache_lengths"],
        num_steps + 1,
        vocab_size,
        ref_tokens,
        fx["table_rows"],
        ref_q,
        ref_q_ids,
        ref_pos,
        ref_slot,
    )
    commit_draft_candidates(fx["commit_slots"], ref_tokens, ref_fmap, ref_ready)

    # --- Fused walk and commit ---
    got_tokens = torch.empty_like(ref_tokens)
    got_q = torch.zeros_like(ref_q)
    got_q_ids = torch.zeros_like(ref_q_ids)
    got_pos = torch.zeros_like(ref_pos)
    got_slot = torch.zeros_like(ref_slot)
    got_fmap = torch.full(
        (pool_size, num_steps + 1), -9, dtype=torch.int32, device="cuda"
    )
    got_ready = torch.zeros((pool_size,), dtype=torch.bool, device="cuda")

    dflash2_sample_path(
        fx["candidate_ids"],
        fx["scores"],
        fx["anchor_token_ids"],
        fx["req_pool_indices"],
        fx["temperature"],
        fx["top_k_pool"],
        fx["top_p_pool"],
        fx["seed_pool"],
        fx["valid_cache_lengths"],
        num_steps + 1,
        vocab_size,
        got_tokens,
        fx["table_rows"],
        got_q,
        got_q_ids,
        got_pos,
        got_slot,
        commit_pool_indices=fx["commit_slots"],
        future_input_map=got_fmap,
        spec_candidates_ready=got_ready,
    )

    assert torch.equal(got_tokens, ref_tokens)
    assert torch.equal(got_fmap, ref_fmap)
    assert torch.equal(got_ready, ref_ready)
    assert torch.equal(got_q, ref_q)
    assert torch.equal(got_q_ids, ref_q_ids)
    assert torch.equal(got_pos, ref_pos)
    assert torch.equal(got_slot, ref_slot)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_walk_commit_no_triton_recompile_gpu():
    from test.utils import assert_no_triton_compile

    def run_bs(bs: int):
        fx = _make_walk_fixture(bs, sampled=False, seed=700 + bs)
        ps, ns, k = fx["pool_size"], fx["num_steps"], fx["top_k"]
        dflash2_sample_path(
            fx["candidate_ids"],
            fx["scores"],
            fx["anchor_token_ids"],
            fx["req_pool_indices"],
            fx["temperature"],
            fx["top_k_pool"],
            fx["top_p_pool"],
            fx["seed_pool"],
            fx["valid_cache_lengths"],
            ns + 1,
            fx["vocab_size"],
            torch.empty((bs, ns + 1), dtype=torch.int32, device="cuda"),
            fx["table_rows"],
            torch.zeros((ps, ns, k), dtype=torch.float32, device="cuda"),
            torch.zeros((ps, ns, k), dtype=torch.int32, device="cuda"),
            torch.zeros((ps, ns + 1), dtype=torch.int32, device="cuda"),
            torch.zeros((ps, ns + 1), dtype=torch.int32, device="cuda"),
            commit_pool_indices=fx["commit_slots"],
            future_input_map=torch.zeros(
                (ps, ns + 1), dtype=torch.int32, device="cuda"
            ),
            spec_candidates_ready=torch.zeros((ps,), dtype=torch.bool, device="cuda"),
        )

    run_bs(1)
    with assert_no_triton_compile(_dflash2_sample_path_kernel):
        for bs in (2, 8, 16):
            run_bs(bs)


def test_commit_kwargs_validated_cpu():
    """Passing commit_pool_indices without future_input_map raises ValueError."""
    fx = _make_walk_fixture(1, sampled=False, seed=1, device="cpu")
    ps, ns, k = fx["pool_size"], fx["num_steps"], fx["top_k"]
    with pytest.raises(ValueError, match="future_input_map"):
        dflash2_sample_path(
            fx["candidate_ids"],
            fx["scores"],
            fx["anchor_token_ids"],
            fx["req_pool_indices"],
            fx["temperature"],
            fx["top_k_pool"],
            fx["top_p_pool"],
            fx["seed_pool"],
            fx["valid_cache_lengths"],
            ns + 1,
            fx["vocab_size"],
            torch.empty((1, ns + 1), dtype=torch.int32),
            fx["table_rows"],
            torch.zeros((ps, ns, k), dtype=torch.float32),
            torch.zeros((ps, ns, k), dtype=torch.int32),
            torch.zeros((ps, ns + 1), dtype=torch.int32),
            torch.zeros((ps, ns + 1), dtype=torch.int32),
            commit_pool_indices=fx["commit_slots"],
        )
