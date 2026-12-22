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

"""Fused greedy verification and draft preparation match the individual operations."""

from __future__ import annotations

import importlib.util
import os
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch
from tokenspeed_kernel.ops.metadata import (
    REQUEST_ENDED,
    apply_stop_conditions,
    dflash_prepare_decode_and_locations,
)
from tokenspeed_kernel.ops.sampling import (
    vocab_topk_merge,
    vocab_topk_merge_verify_stop,
)

register_cuda_ci(est_time=25, suite="runtime-1gpu")


def _kernel_test_utils():
    kernel_test_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tokenspeed-kernel",
        "test",
    )
    spec = importlib.util.spec_from_file_location(
        "fused_verify_test_utils",
        os.path.join(kernel_test_dir, "utils.py"),
    )
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


def make_v1_fixture(
    bs: int,
    *,
    ranks: int = 8,
    width: int = 8,
    num_stop_ids: int = 4,
    synthetic: bool = False,
    seed: int = 0,
    device: str = "cuda",
) -> dict[str, torch.Tensor | int | None]:
    """Build deterministic V1 inputs covering stop-in-run, accept 1 & 8,
    padding rows, already-stopped rows, budget clamp, ties, and all-NaN."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rows = bs * width
    vals = torch.randn((ranks, rows), generator=gen, dtype=torch.float32)
    ids = torch.randint(0, 64, (ranks, rows), generator=gen, dtype=torch.int32).to(
        torch.float32
    )
    # Plant ties on row 0 and all-NaN on the last row when bs >= 2.
    vals[0, 0] = 3.5
    vals[ranks - 1, 0] = 3.5
    ids[0, 0] = 17.0
    ids[ranks - 1, 0] = 29.0
    if bs >= 2:
        vals[:, rows - 1] = float("nan")

    pairs = torch.stack([vals, ids], dim=-1).contiguous().to(device)
    candidates = torch.randint(0, 64, (bs, width), generator=gen, dtype=torch.int32).to(
        device
    )
    # Force row 0 to match all width-1 draft tokens (accept == width == 8)
    # by setting candidates[0, 1:] to the rank-winning tokens of rows 0..width-2.
    best_tok_cpu = torch.empty(rows, dtype=torch.int32)
    for r in range(rows):
        col_v = vals[:, r]
        if torch.isnan(col_v).all():
            best_tok_cpu[r] = -1
        else:
            clean = torch.where(torch.isnan(col_v), torch.tensor(float("-inf")), col_v)
            best_rank = int(torch.argmax(clean).item())
            best_tok_cpu[r] = int(ids[best_rank, r].item())
    candidates[0, 1:] = best_tok_cpu[: width - 1].to(device)
    if bs >= 2:
        # Force row 1 to reject at step 0 (accept == 1)
        candidates[1, 1] = int(best_tok_cpu[width].item()) + 1

    pool_size = bs + 4
    padding_index = pool_size
    req_pool_indices = torch.arange(1, bs + 1, dtype=torch.int64, device=device)
    if bs >= 4:
        req_pool_indices[-1] = padding_index

    valid_cache_lengths = torch.full(
        (pool_size + 1,), 10, dtype=torch.int32, device=device
    )
    token_limits = torch.full((pool_size + 1,), 100, dtype=torch.int32, device=device)
    if bs >= 3:
        # Tight budget clamp on row 2 (budget = 3)
        token_limits[int(req_pool_indices[2].item())] = 14

    stop_token_ids = torch.full(
        (pool_size + 1, num_stop_ids), -1, dtype=torch.int32, device=device
    )
    # Put a stop token inside row 0's accepted run (position 3) when bs >= 2
    if bs >= 2:
        stop_token_ids[int(req_pool_indices[0].item()), 0] = int(best_tok_cpu[3].item())

    stopped = torch.zeros((pool_size + 1,), dtype=torch.bool, device=device)
    if bs >= 5:
        stopped[int(req_pool_indices[4].item())] = True

    synthetic_lengths = None
    if synthetic:
        synthetic_lengths = torch.randint(
            1, width + 1, (bs,), generator=gen, dtype=torch.int32
        ).to(device)
        synthetic_lengths[0] = width
        if bs >= 2:
            synthetic_lengths[1] = 1

    return {
        "pairs": pairs,
        "candidates": candidates,
        "synthetic_lengths": synthetic_lengths,
        "req_pool_indices": req_pool_indices,
        "valid_cache_lengths": valid_cache_lengths,
        "stop_token_ids": stop_token_ids,
        "token_limits": token_limits,
        "stopped": stopped,
        "padding_index": padding_index,
        "width": width,
    }


def make_v2_fixture(
    bs: int,
    *,
    verify_width: int = 8,
    draft_width: int = 8,
    num_groups: int = 2,
    max_num_pages: int = 16,
    expansion: int = 8,
    with_anchor: bool = True,
    seed: int = 0,
    device: str = "cuda",
) -> dict[str, torch.Tensor | int | None]:
    """Build deterministic V2 inputs covering accept 1 & 8, prefix clamp,
    anchor clamp, page overflow, and page <= 0 -> 0."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pool_size = bs + 4
    output_tokens = torch.randint(
        0, 500, (bs * verify_width,), generator=gen, dtype=torch.int32
    ).to(device)
    accept_lengths = torch.randint(
        1, verify_width + 1, (bs,), generator=gen, dtype=torch.int32
    ).to(device)
    accept_lengths[0] = 1
    if bs >= 2:
        accept_lengths[1] = verify_width
    req_pool_indices = torch.arange(1, bs + 1, dtype=torch.int64, device=device)
    valid_cache_lengths = torch.randint(
        0, 200, (pool_size + 1,), generator=gen, dtype=torch.int32
    ).to(device)
    max_draft_prefix = 256
    if bs >= 3:
        valid_cache_lengths[int(req_pool_indices[2].item())] = max_draft_prefix + 50

    page_sizes = torch.tensor(
        [16 if g == 0 else 64 for g in range(num_groups)],
        dtype=torch.int32,
        device=device,
    )
    tables = torch.randint(
        1, 100, (num_groups, bs, max_num_pages), generator=gen, dtype=torch.int32
    ).to(device)
    if bs >= 2:
        tables[0, 1, 0] = 0  # page <= 0 -> loc 0

    return {
        "output_tokens": output_tokens,
        "accept_lengths": accept_lengths,
        "req_pool_indices": req_pool_indices,
        "valid_cache_lengths": valid_cache_lengths,
        "tables": tables,
        "page_sizes": page_sizes,
        "verify_width": verify_width,
        "draft_width": draft_width,
        "max_draft_prefix": max_draft_prefix,
        "anchor_vocab_limit": 250 if with_anchor else 0,
        "with_anchor": with_anchor,
        "spec_num_tokens": draft_width,
        "max_context_len": 1024,
        "expansion": expansion,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("bs", [1, 2, 8, 16])
@pytest.mark.parametrize(
    ("synthetic", "empty_first"), [(False, False), (True, False), (True, True)]
)
def test_verify_stop_bitwise_matches_unfused_sequence(
    bs: int, synthetic: bool, empty_first: bool
):
    fx = make_v1_fixture(bs, synthetic=synthetic, seed=100 + bs + int(synthetic))
    pairs = fx["pairs"]
    candidates = fx["candidates"]
    synthetic_lengths = fx["synthetic_lengths"]
    if empty_first:
        # Row zero has no preceding target. Run under a GPU memory checker
        # to catch a read before either the target or the pair buffer.
        synthetic_lengths[0] = 0
    req_pool_indices = fx["req_pool_indices"]
    valid_cache_lengths = fx["valid_cache_lengths"]
    stop_token_ids = fx["stop_token_ids"]
    token_limits = fx["token_limits"]
    padding_index = int(fx["padding_index"])
    width = int(fx["width"])
    rows = bs * width

    from tokenspeed.runtime.sampling.backends.greedy import (
        _verify_chain_greedy,
        _verify_chain_greedy_synthetic,
    )

    # --- Old unfused sequence (#7 + #8 + #9) ---
    ref_ids = torch.empty((rows, 1), dtype=torch.int64, device="cuda")
    ref_scores = torch.empty((rows, 1), dtype=torch.float32, device="cuda")
    vocab_topk_merge(pairs, 1, None, ref_ids, ref_scores, nan_policy="ignore")
    ref_predict = torch.empty(rows, dtype=torch.int32, device="cuda")
    ref_accept_idx = torch.empty((bs, width), dtype=torch.int32, device="cuda")
    ref_accept_len = torch.empty(bs, dtype=torch.int32, device="cuda")
    verify_args = (
        ref_predict,
        ref_accept_idx,
        ref_accept_len,
        candidates,
        ref_ids.view(bs, width),
        bs,
        width,
    )
    if synthetic_lengths is not None:
        _verify_chain_greedy_synthetic(
            *verify_args, synthetic_lengths, include_bonus=True
        )
    else:
        _verify_chain_greedy(*verify_args, include_bonus=True)
    ref_stopped = fx["stopped"].clone()
    ref_request_ends = torch.empty(bs, dtype=torch.int32, device="cuda")
    apply_stop_conditions(
        req_pool_indices,
        ref_predict,
        ref_accept_len,
        torch.full((bs,), width, dtype=torch.int32, device="cuda"),
        torch.empty((0,), dtype=torch.int32, device="cuda"),
        valid_cache_lengths,
        stop_token_ids,
        token_limits,
        ref_stopped,
        ref_request_ends,
        num_extends=0,
        num_prefill_outputs=0,
        decode_width=width,
        padding_index=padding_index,
    )

    # --- New fused V1 ---
    got_predict = torch.empty_like(ref_predict)
    got_accept_idx = torch.empty_like(ref_accept_idx)
    got_accept_len = torch.empty_like(ref_accept_len)
    got_stopped = fx["stopped"].clone()
    got_request_ends = torch.empty_like(ref_request_ends)
    vocab_topk_merge_verify_stop(
        pairs=pairs,
        candidates=candidates,
        synthetic_lengths=synthetic_lengths,
        predicts=got_predict,
        accept_index=got_accept_idx,
        accept_lengths=got_accept_len,
        req_pool_indices=req_pool_indices,
        valid_cache_lengths=valid_cache_lengths,
        stop_token_ids=stop_token_ids,
        token_limits=token_limits,
        stopped=got_stopped,
        request_ends=got_request_ends,
        padding_index=padding_index,
        ended_code=REQUEST_ENDED,
    )

    if empty_first:
        for tokens, indices, lengths in (
            (ref_predict, ref_accept_idx, ref_accept_len),
            (got_predict, got_accept_idx, got_accept_len),
        ):
            assert lengths[0].item() == 0
            assert (indices[0] == -1).all()
            assert (tokens[:width] == 0).all()
    assert torch.equal(got_predict, ref_predict)
    assert torch.equal(got_accept_idx, ref_accept_idx)
    assert torch.equal(got_accept_len, ref_accept_len)
    assert torch.equal(got_stopped, ref_stopped)
    assert torch.equal(got_request_ends, ref_request_ends)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("replay", [False, True])
def test_all_nan_verify_preserves_raw_ids_until_frontier(replay):
    from tokenspeed_kernel.ops.metadata import advance_accepted_frontier

    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.grammar.capturable_grammar import CapturableGrammarExecutor

    fx = make_v1_fixture(1)
    fx.pop("width")
    fx["pairs"][:, 0, 0] = float("nan")
    pack = torch.empty(9, dtype=torch.int32, device="cuda")
    tokens, accepted = pack[:8], pack[8:]
    indices = torch.empty_like(fx["candidates"])
    ends = torch.empty_like(accepted)

    def verify():
        vocab_topk_merge_verify_stop(
            **fx,
            predicts=tokens,
            accept_lengths=accepted,
            accept_index=indices,
            request_ends=ends,
            ended_code=REQUEST_ENDED,
        )

    verify()
    if replay:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            verify()
        tokens.zero_()
        graph.replay()
    raw = tokens.clone()
    assert raw[0].item() == -1
    assert accepted.item() == 1
    # HIP uses eager grammar. The capturable grammar reads on a side stream.
    grammar = None
    if torch.version.hip is None:
        grammar = CapturableGrammarExecutor(1, 64, max_tokens_per_req=8)
        grammar.schedule_post_sampler(tokens, accepted)
    draft = DFlash._current_tokens_from_output(tokens, accepted, 0, 8)
    if grammar is not None:
        grammar.join_post_sampler()
    advance_accepted_frontier(
        fx["req_pool_indices"],
        torch.ones_like(accepted),
        accepted,
        fx["valid_cache_lengths"],
        0,
        fx["padding_index"],
        packed_output=(tokens, 64),
    )
    assert torch.equal(pack[:8], raw.clamp(0, 63))
    assert draft.item() == -1
    if grammar is not None:
        assert grammar.output_tokens[0].item() == -1
    assert pack[8].item() == 1
    assert fx["valid_cache_lengths"][1].item() == 11


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("bs", [1, 2, 8, 16])
@pytest.mark.parametrize("with_anchor", [False, True])
def test_draft_prep_bitwise_matches_unfused_sequence(bs: int, with_anchor: bool):
    from tokenspeed.runtime.execution.cache_loc_kernel import dflash_prepare_decode
    from tokenspeed.runtime.layers.attention.backends.paged.write_locations import (
        window_write_locations,
    )

    fx = make_v2_fixture(bs, with_anchor=with_anchor, seed=200 + bs + int(with_anchor))
    draft_width = int(fx["draft_width"])
    verify_width = int(fx["verify_width"])
    expansion = int(fx["expansion"])
    num_groups = fx["tables"].shape[0]
    page_sizes_cpu = tuple(int(x) for x in fx["page_sizes"].cpu().tolist())

    # --- Old unfused sequence (#11 + #12 + #13) ---
    ref_draft_seq = torch.empty(bs, dtype=torch.int32, device="cuda")
    ref_block_end = torch.empty(bs, dtype=torch.int32, device="cuda")
    ref_block_ids = torch.full((bs, draft_width), -7, dtype=torch.int32, device="cuda")
    ref_block_pos = torch.empty((bs, draft_width), dtype=torch.int64, device="cuda")
    ref_anchor = (
        torch.empty(bs, dtype=torch.int64, device="cuda") if with_anchor else None
    )
    dflash_prepare_decode(
        output_tokens=fx["output_tokens"],
        accept_lengths=fx["accept_lengths"],
        req_pool_indices=fx["req_pool_indices"],
        valid_cache_lengths=fx["valid_cache_lengths"],
        draft_seq_lens=ref_draft_seq,
        block_end_lens=ref_block_end,
        block_ids=ref_block_ids,
        block_positions=ref_block_pos,
        verify_width=verify_width,
        draft_query_width=draft_width,
        max_draft_prefix=int(fx["max_draft_prefix"]),
        anchor_token_ids=ref_anchor,
        anchor_vocab_limit=int(fx["anchor_vocab_limit"]),
    )
    ref_decode_seq = torch.empty(bs * expansion, dtype=torch.int32, device="cuda")
    clamped = ref_block_end.clamp(
        min=int(fx["spec_num_tokens"]), max=int(fx["max_context_len"])
    )
    ref_decode_seq.view(bs, expansion).copy_(clamped.unsqueeze(1))

    ref_locs = torch.empty(
        (num_groups, bs * draft_width), dtype=torch.int64, device="cuda"
    )
    window_write_locations(
        fx["tables"],
        fx["page_sizes"],
        ref_draft_seq,
        ref_locs,
        bs,
        draft_width,
        page_sizes_cpu=page_sizes_cpu,
    )

    # --- New fused V2 ---
    got_draft_seq = torch.empty_like(ref_draft_seq)
    got_block_end = torch.empty_like(ref_block_end)
    got_block_ids = torch.full((bs, draft_width), -7, dtype=torch.int32, device="cuda")
    got_block_pos = torch.empty_like(ref_block_pos)
    got_anchor = torch.empty_like(ref_anchor) if with_anchor else None
    got_decode_seq = torch.empty_like(ref_decode_seq)
    got_locs = torch.empty_like(ref_locs)

    dflash_prepare_decode_and_locations(
        output_tokens=fx["output_tokens"],
        accept_lengths=fx["accept_lengths"],
        req_pool_indices=fx["req_pool_indices"],
        valid_cache_lengths=fx["valid_cache_lengths"],
        draft_seq_lens=got_draft_seq,
        block_end_lens=got_block_end,
        block_ids=got_block_ids,
        block_positions=got_block_pos,
        anchor_token_ids=got_anchor,
        decode_seq_lens=got_decode_seq,
        tables=fx["tables"],
        page_sizes=fx["page_sizes"],
        decode_locs=got_locs,
        verify_width=verify_width,
        draft_query_width=draft_width,
        max_draft_prefix=int(fx["max_draft_prefix"]),
        anchor_vocab_limit=int(fx["anchor_vocab_limit"]),
        spec_num_tokens=int(fx["spec_num_tokens"]),
        max_context_len=int(fx["max_context_len"]),
        expansion=expansion,
    )

    assert torch.equal(got_draft_seq, ref_draft_seq)
    assert torch.equal(got_block_end, ref_block_end)
    assert torch.equal(got_block_ids, ref_block_ids)
    assert torch.equal(got_block_pos, ref_block_pos)
    if with_anchor:
        assert torch.equal(got_anchor, ref_anchor)
    assert torch.equal(got_decode_seq, ref_decode_seq)
    assert torch.equal(got_locs, ref_locs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_fused_decode_no_triton_recompile_across_batch_sizes():
    assert_no_triton_compile = _kernel_test_utils().assert_no_triton_compile
    from tokenspeed_kernel.ops.metadata.dflash_prep import (
        _dflash_prepare_decode_and_locations_kernel,
    )
    from tokenspeed_kernel.ops.sampling.triton.vocab_topk import (
        _vocab_topk_merge_verify_stop_kernel,
    )

    # Warm up at bs=1
    fx1 = make_v1_fixture(1, synthetic=False, seed=1)
    bs, width = 1, int(fx1["width"])
    vocab_topk_merge_verify_stop(
        pairs=fx1["pairs"],
        candidates=fx1["candidates"],
        synthetic_lengths=None,
        predicts=torch.empty(bs * width, dtype=torch.int32, device="cuda"),
        accept_index=torch.empty((bs, width), dtype=torch.int32, device="cuda"),
        accept_lengths=torch.empty(bs, dtype=torch.int32, device="cuda"),
        req_pool_indices=fx1["req_pool_indices"],
        valid_cache_lengths=fx1["valid_cache_lengths"],
        stop_token_ids=fx1["stop_token_ids"],
        token_limits=fx1["token_limits"],
        stopped=fx1["stopped"].clone(),
        request_ends=torch.empty(bs, dtype=torch.int32, device="cuda"),
        padding_index=int(fx1["padding_index"]),
        ended_code=REQUEST_ENDED,
    )

    fx2 = make_v2_fixture(1, with_anchor=True, seed=2)
    dflash_prepare_decode_and_locations(
        output_tokens=fx2["output_tokens"],
        accept_lengths=fx2["accept_lengths"],
        req_pool_indices=fx2["req_pool_indices"],
        valid_cache_lengths=fx2["valid_cache_lengths"],
        draft_seq_lens=torch.empty(1, dtype=torch.int32, device="cuda"),
        block_end_lens=torch.empty(1, dtype=torch.int32, device="cuda"),
        block_ids=torch.empty((1, 8), dtype=torch.int32, device="cuda"),
        block_positions=torch.empty((1, 8), dtype=torch.int64, device="cuda"),
        anchor_token_ids=torch.empty(1, dtype=torch.int64, device="cuda"),
        decode_seq_lens=torch.empty(8, dtype=torch.int32, device="cuda"),
        tables=fx2["tables"],
        page_sizes=fx2["page_sizes"],
        decode_locs=torch.empty((2, 8), dtype=torch.int64, device="cuda"),
        verify_width=8,
        draft_query_width=8,
        max_draft_prefix=256,
        anchor_vocab_limit=250,
        spec_num_tokens=8,
        max_context_len=1024,
        expansion=8,
    )

    with assert_no_triton_compile(
        _vocab_topk_merge_verify_stop_kernel,
        _dflash_prepare_decode_and_locations_kernel,
    ):
        for bs in (2, 8, 16):
            f1 = make_v1_fixture(bs, synthetic=False, seed=10 + bs)
            vocab_topk_merge_verify_stop(
                pairs=f1["pairs"],
                candidates=f1["candidates"],
                synthetic_lengths=None,
                predicts=torch.empty(bs * width, dtype=torch.int32, device="cuda"),
                accept_index=torch.empty((bs, width), dtype=torch.int32, device="cuda"),
                accept_lengths=torch.empty(bs, dtype=torch.int32, device="cuda"),
                req_pool_indices=f1["req_pool_indices"],
                valid_cache_lengths=f1["valid_cache_lengths"],
                stop_token_ids=f1["stop_token_ids"],
                token_limits=f1["token_limits"],
                stopped=f1["stopped"].clone(),
                request_ends=torch.empty(bs, dtype=torch.int32, device="cuda"),
                padding_index=int(f1["padding_index"]),
                ended_code=REQUEST_ENDED,
            )
            f2 = make_v2_fixture(bs, with_anchor=True, seed=20 + bs)
            dflash_prepare_decode_and_locations(
                output_tokens=f2["output_tokens"],
                accept_lengths=f2["accept_lengths"],
                req_pool_indices=f2["req_pool_indices"],
                valid_cache_lengths=f2["valid_cache_lengths"],
                draft_seq_lens=torch.empty(bs, dtype=torch.int32, device="cuda"),
                block_end_lens=torch.empty(bs, dtype=torch.int32, device="cuda"),
                block_ids=torch.empty((bs, 8), dtype=torch.int32, device="cuda"),
                block_positions=torch.empty((bs, 8), dtype=torch.int64, device="cuda"),
                anchor_token_ids=torch.empty(bs, dtype=torch.int64, device="cuda"),
                decode_seq_lens=torch.empty(bs * 8, dtype=torch.int32, device="cuda"),
                tables=f2["tables"],
                page_sizes=f2["page_sizes"],
                decode_locs=torch.empty((2, bs * 8), dtype=torch.int64, device="cuda"),
                verify_width=8,
                draft_query_width=8,
                max_draft_prefix=256,
                anchor_vocab_limit=250,
                spec_num_tokens=8,
                max_context_len=1024,
                expansion=8,
            )


def test_fused_verify_selection_cpu():
    from dataclasses import replace

    from tokenspeed_kernel.ops.sampling import FullVocabTopK

    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.execution.tree_spec import TreeSpec, TreeSpecConfig
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend

    ex = ModelExecutor.__new__(ModelExecutor)
    ex.sampling_backend = GreedySamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=1,
            max_draft_tokens_per_req=8,
            max_req_pool_size=2,
            vocab_size=16,
            device="cpu",
            tp_group=(0, 1),
            enable_tp_sync=False,
        )
    )
    ex._simulated_accept_length = None
    ex.tree_spec = None
    ex.full_vocab_topk = None
    ex.drafter = BaseDrafter(spec_num_tokens=8)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=0,
        input_num_tokens=8,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 1, 8),
    )
    shard = SampledVocabShard(
        logits=torch.zeros((8, 8)),
        columns=8,
        vocab_start=0,
        logit_scale=None,
        softcap=None,
        softcap_form=None,
        tp_size=2,
        tp_group=(0, 1),
        gather_full=lambda x: torch.cat((x, x), dim=1),
    )
    out = LogitsProcessorOutput(next_token_logits=None, vocab_shard=shard)
    cand = torch.zeros((1, 8), dtype=torch.int32)
    assert ex._can_use_fused_verify_stop(out, ctx, cand)
    assert not ex._can_use_fused_verify_stop(out, ctx, None)
    for other in (
        replace(ctx, num_extends=1),
        replace(ctx, decode_input_ids=[1]),
        replace(ctx, decode_query_indptr=torch.tensor([0, 8])),
        replace(ctx, sampled_top_k=4),
    ):
        assert not ex._can_use_fused_verify_stop(out, other, cand)
    ex._simulated_accept_length = 4
    assert not ex._can_use_fused_verify_stop(out, ctx, cand)
    ex._simulated_accept_length = None
    ex.tree_spec = TreeSpec(
        TreeSpecConfig(topk=2, num_steps=3, num_nodes=8), 1, torch.device("cpu")
    )
    assert not ex._can_use_fused_verify_stop(out, ctx, cand)
    ex.tree_spec = None
    ex.full_vocab_topk = FullVocabTopK(
        k=2, vocab_block=16, form="direct", solution=None
    )
    assert not ex._can_use_fused_verify_stop(out, ctx, cand)
    ex.full_vocab_topk = None

    class RejectAll(BaseDrafter):
        def rewrite_verify_outputs(self, ctx, tokens, lengths):
            return tokens, torch.zeros_like(lengths)

    ex.drafter = RejectAll(spec_num_tokens=8)
    assert not ex._can_use_fused_verify_stop(out, ctx, cand)


def _make_draft_router():
    from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups

    from tokenspeed.runtime.layers.attention.backends.paged.mha import MHAAttnBackend
    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        CacheGroupRouter,
    )
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

    component = MHAConfig(
        backend_name="triton",
        num_attention_heads=2,
        num_kv_heads=2,
        head_dim=8,
        attn_tp_size=1,
    )
    config = AttnConfig(
        device="cpu",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        context_len=512,
        max_bs=1,
        max_resident_requests=1,
        speculative_num_draft_tokens=4,
        is_draft=True,
        components=(component,),
    )
    leaf = MHAAttnBackend(config, component, kernel_page_size=128)
    router = CacheGroupRouter(
        lambda gid, grain: leaf,
        is_draft=True,
        spec_num_tokens=4,
        device="cpu",
        consumed_group_ids=None,
    )
    group = CacheGroupSpec("kv", "full_history", 128, 1, replayable=False)
    router.set_cache_pool(make_mha_pool_for_groups((group,), device="cpu"))
    router.init_cuda_graph_state(1)
    return router, leaf


def test_fused_draft_prep_requires_capture_and_native_block():
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2
    from tokenspeed.runtime.execution.drafter.inkling2 import Inkling2DSpark

    router, leaf = _make_draft_router()
    for cls in (DFlash2, Inkling2DSpark):
        # Only the draft's router is used. No device model is loaded.
        drafter = cls.__new__(cls)
        BaseDrafter.__init__(drafter, spec_num_tokens=4, attn_backend=router)
        assert drafter._fused_prep_targets(capturing=False) is None
        targets = drafter._fused_prep_targets(capturing=True)
        if cls is Inkling2DSpark:
            assert targets is None
        else:
            lengths, expansion, width, limit, stacks = targets
            assert (width, limit) == (4, 512)
            lengths[:expansion].fill_(123)
            assert (leaf.decode_seq_lens_buffer[:expansion] == 123).all()
            assert stacks is router.stacks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gather_clamped_no_triton_recompile_gpu():
    assert_no_triton_compile = _kernel_test_utils().assert_no_triton_compile
    from tokenspeed_kernel.ops.metadata import gather_clamped_decode_inputs
    from tokenspeed_kernel.ops.metadata.dflash_prep import (
        _gather_clamped_decode_inputs_kernel,
    )

    fmap1 = torch.zeros((4, 8), dtype=torch.int32, device="cuda")
    slots1 = torch.tensor([1], dtype=torch.int64, device="cuda")
    out1 = torch.empty(8, dtype=torch.int32, device="cuda")
    gather_clamped_decode_inputs(fmap1, slots1, out1, 200, 120)

    with assert_no_triton_compile(_gather_clamped_decode_inputs_kernel):
        for bs in (2, 8, 16):
            fmap = torch.zeros((bs + 4, 8), dtype=torch.int32, device="cuda")
            slots = torch.arange(1, bs + 1, dtype=torch.int64, device="cuda")
            out = torch.empty(bs * 8, dtype=torch.int32, device="cuda")
            gather_clamped_decode_inputs(fmap, slots, out, 200, 120)


def test_inkling2_draft_native_override_decode_path_cpu(monkeypatch):
    """Real Inkling2DSpark._draft_native only accepts (current_tokens, prepared);
    calling DFlash.run with commit_indices=None must not pass commit_indices."""
    from types import SimpleNamespace

    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter import dflash as dflash_mod
    from tokenspeed.runtime.execution.drafter.inkling2 import Inkling2DSpark
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

    expected = torch.tensor([[17]], dtype=torch.int32)

    def _fake_parent_draft_native(self, current_tokens, prepared=False):
        return expected if prepared else torch.zeros_like(expected)

    monkeypatch.setattr(dflash_mod.DFlash, "_draft_native", _fake_parent_draft_native)
    monkeypatch.setattr(dflash_mod, "dflash_prepare_decode", lambda **kw: None)
    monkeypatch.setattr(dflash_mod, "is_current_stream_capturing", lambda dev: False)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(wait_event=lambda e: None)
    )

    inst = object.__new__(Inkling2DSpark)
    inst.target_model = object()
    inst.draft_sampler = None
    inst._context_written = True
    inst._context_join_event = None
    inst._anchor_vocab_limit = None
    inst.spec_num_tokens = 8
    inst.draft_query_width = 8
    inst.block_ids_buf = torch.zeros((2, 8), dtype=torch.int32)
    inst.block_positions_buf = torch.zeros((2, 8), dtype=torch.int64)
    inst.draft_seq_lens_buf = torch.zeros((2,), dtype=torch.int32)
    inst.draft_block_end_lens_buf = torch.zeros((2,), dtype=torch.int32)
    inst.anchor_token_ids_buf = torch.zeros((2,), dtype=torch.int64)
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates

    inst.input_buffers = InputBuffers(
        max_bs=2,
        max_num_tokens=16,
        state_write_padding_pool_index=3,
        device="cpu",
        reads_state_checkpoints=False,
    )
    inst.runtime_states = RuntimeStates(3, 256, 256, 8, device="cpu")
    inst.attn_backend, _ = _make_draft_router()
    base_ctx = ForwardContext(
        attn_backend=inst.attn_backend,
        token_to_kv_pool=None,
        bs=1,
        num_extends=0,
        input_num_tokens=8,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 1, 8),
    )
    out = inst.run(
        base_ctx=base_ctx,
        logits_output=None,
        output_tokens=torch.zeros((8,), dtype=torch.int32),
        accept_lengths=torch.ones((1,), dtype=torch.int32),
    )
    assert torch.equal(out, expected)
