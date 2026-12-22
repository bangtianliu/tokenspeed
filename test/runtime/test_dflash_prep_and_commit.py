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

"""DFLASH decode prep: clamped anchor ids, and the block mask-embedding fill."""

import importlib.util
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=15, suite="runtime-1gpu")

from tokenspeed_kernel.ops.embedding.triton import (  # noqa: E402
    _vocab_shard_block_mask_embedding_kernel,
    vocab_shard_block_mask_embedding,
    vocab_shard_embedding,
)

from tokenspeed.runtime.execution.cache_loc_kernel import (  # noqa: E402
    dflash_prepare_decode,
    dflash_prepare_decode_kernel,
)
from tokenspeed.runtime.execution.drafter.dflash import (  # noqa: E402
    vocab_shard_ranges,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import (  # noqa: E402
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)


def _kernel_test_utils():
    kernel_test_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tokenspeed-kernel",
        "test",
    )
    spec = importlib.util.spec_from_file_location(
        "dflash_prep_kernel_test_utils",
        os.path.join(kernel_test_dir, "utils.py"),
    )
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_vocab_shard_ranges_select_the_rows_of_the_partial_lookup(tp_rank):
    """The ranges the block mask-embedding fill takes from a real TP2
    embedding (original vocab 1010 padded to 1024, 16 added ids) pick the
    same rows, and zero the same ids, as the embedding's own lookup."""
    embedding = VocabParallelEmbedding(
        1026,
        8,
        params_dtype=torch.float32,
        org_num_embeddings=1010,
        padding_size=64,
        tp_rank=tp_rank,
        tp_size=2,
        tp_group=(0, 1),
    )
    with torch.no_grad():
        embedding.weight.copy_(
            torch.arange(embedding.weight.numel(), dtype=torch.float32).view_as(
                embedding.weight
            )
        )
    # Both shards' original ids, the padded tail, the added ids, and past them.
    ids = torch.tensor([0, 1, 511, 512, 513, 1009, 1010, 1017, 1025, 1026, 2000])
    org_range, num_org_padding, added_range = vocab_shard_ranges(embedding)
    local, outside = get_masked_input_and_mask(
        ids, *org_range, num_org_padding, *added_range
    )
    want = embedding.weight[local].masked_fill(outside[:, None], 0.0)
    assert torch.equal(embedding._partial_lookup(ids), want)
    # Each shard's first original id is its row 0; ids past the vocab are
    # outside every shard.
    first_id = 512 * tp_rank
    assert local[ids == first_id].tolist() == [0]
    assert not outside[ids == first_id].item()
    assert outside[ids == 2000].item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP GPU")
def test_dflash_prepare_decode_writes_clamped_anchor_ids_without_recompile():
    device = torch.device("cuda")
    verify_width = 8
    draft_query_width = 8
    valid_cache_lengths = torch.tensor(
        [10, 200, 5000, 3], dtype=torch.int64, device=device
    )

    def run_once(bs: int, max_draft_prefix: int, vocab_limit: int, tokens):
        output_tokens = torch.tensor(tokens, dtype=torch.int32, device=device)
        accept_lengths = torch.tensor(
            [1, 8, 3, 2][:bs], dtype=torch.int32, device=device
        )
        req_pool_indices = torch.tensor(
            [3, 1, 0, 2][:bs], dtype=torch.int32, device=device
        )
        draft_seq_lens = torch.empty(bs, dtype=torch.int64, device=device)
        block_end_lens = torch.empty(bs, dtype=torch.int64, device=device)
        block_ids = torch.full(
            (bs, draft_query_width), 999, dtype=torch.int32, device=device
        )
        block_positions = torch.empty(
            (bs, draft_query_width), dtype=torch.int64, device=device
        )
        anchor_ids = torch.empty(bs, dtype=torch.int64, device=device)

        dflash_prepare_decode(
            output_tokens=output_tokens,
            accept_lengths=accept_lengths,
            req_pool_indices=req_pool_indices,
            valid_cache_lengths=valid_cache_lengths,
            draft_seq_lens=draft_seq_lens,
            block_end_lens=block_end_lens,
            block_ids=block_ids,
            block_positions=block_positions,
            verify_width=verify_width,
            draft_query_width=draft_query_width,
            max_draft_prefix=max_draft_prefix,
            anchor_token_ids=anchor_ids,
            anchor_vocab_limit=vocab_limit,
        )
        expected = block_ids[:, 0].to(torch.int64).clamp(0, vocab_limit)
        assert torch.equal(anchor_ids, expected)

    # Warm up specialization for WRITE_ANCHOR_IDS=True.
    run_once(1, 1024, 100, [[-5, 1, 2, 3, 4, 5, 6, 7]])
    with _kernel_test_utils().assert_no_triton_compile(dflash_prepare_decode_kernel):
        run_once(
            4,
            4096,
            50,
            [
                [-3, 1, 2, 3, 4, 5, 6, 7],
                [0, 1, 2, 3, 4, 5, 6, 999],
                [10, 20, 30, 40, 50, 60, 70, 80],
                [0, 50, 2, 3, 4, 5, 6, 7],
            ],
        )
        run_once(
            2,
            100,
            1000,
            [
                [0, 1, 2, 3, 4, 5, 6, 7],
                [0, 1, 2, 3, 4, 5, 6, 1000],
            ],
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP GPU")
def test_vocab_shard_block_mask_embedding_bitwise_and_no_recompile():
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(42)
    hidden = 4096
    block_width = 8
    weight = torch.randn((40, hidden), dtype=torch.bfloat16, device=device, generator=g)
    mask_embed = torch.randn(
        (hidden,), dtype=torch.bfloat16, device=device, generator=g
    )
    org_range = (10, 30)
    num_org_padding = 4
    added_range = (100, 116)

    def check(anchor_ids: torch.Tensor):
        got = vocab_shard_block_mask_embedding(
            weight,
            anchor_ids,
            mask_embed,
            block_width,
            org_range,
            num_org_padding,
            added_range,
        )
        bs = anchor_ids.shape[0]
        block_ids = torch.full((bs, block_width), 777, dtype=torch.int32, device=device)
        block_ids[:, 0] = anchor_ids
        want = vocab_shard_embedding(
            weight, block_ids.reshape(-1), org_range, num_org_padding, added_range
        )
        want.view(bs, block_width, hidden)[:, 1:].copy_(mask_embed)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))

    check(torch.tensor([12], dtype=torch.int32, device=device))
    with _kernel_test_utils().assert_no_triton_compile(
        _vocab_shard_block_mask_embedding_kernel
    ):
        # Mix of in-shard original, out-of-shard, and added-vocab anchor IDs,
        # plus non-contiguous stride on anchor_ids.
        full = torch.tensor(
            [[5, 99], [10, 99], [29, 99], [100, 99], [115, 99], [200, 99]],
            dtype=torch.int32,
            device=device,
        )
        check(full[:, 0])
        check(torch.tensor([15, 105], dtype=torch.int32, device=device))
