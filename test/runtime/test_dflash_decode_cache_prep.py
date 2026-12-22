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

"""Fused decode-only DFLASH prefix-length advance and context slot resolve."""

import importlib.util
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=15, suite="runtime-1gpu")

from tokenspeed.runtime.execution.cache_loc_kernel import (  # noqa: E402
    compute_out_cache_loc_uniform,
    dflash_decode_cache_prep,
    dflash_decode_cache_prep_kernel,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def _kernel_test_utils():
    kernel_test_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tokenspeed-kernel",
        "test",
    )
    spec = importlib.util.spec_from_file_location(
        "dflash_decode_cache_prep_kernel_test_utils",
        os.path.join(kernel_test_dir, "utils.py"),
    )
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


@pytest.mark.parametrize("bs", [1, 4, 8])
@pytest.mark.parametrize("width", [1, 8, 16])
@pytest.mark.parametrize("page_size", [16, 64])
def test_dflash_decode_cache_prep_matches_unfused(bs, width, page_size):
    device = "cuda"
    max_pages = 8
    pool_size = 32
    req_pool_indices = torch.arange(bs, device=device, dtype=torch.int64) * 2 + 1
    valid_cache_lengths = (
        torch.arange(pool_size + 1, device=device, dtype=torch.int32) * 7
    )
    accept_lengths = (torch.arange(bs, device=device, dtype=torch.int32) % width) + 1

    # Mix normal positions, page boundaries, hole pages (<=0), and overflow.
    starts = torch.tensor(
        [
            (i * (page_size - 2)) if i % 3 != 2 else (max_pages * page_size - 2)
            for i in range(bs)
        ],
        device=device,
        dtype=torch.int64,
    )
    positions = (
        starts.unsqueeze(1)
        + torch.arange(width, device=device, dtype=torch.int64).unsqueeze(0)
    ).reshape(-1)

    page_table = (
        torch.arange(bs * max_pages, device=device, dtype=torch.int32).view(
            bs, max_pages
        )
        + 10
    )
    if max_pages > 2:
        page_table[:, 2] = 0  # hole page -> must route to slot 0

    # Unfused reference: run the torch default AttentionBackend.draft_decode_cache_prep
    # on the same inputs (proves fused CUDA kernel == torch/CPU default).
    import types
    from types import SimpleNamespace

    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend

    ref_seq_lens = torch.empty(bs, device=device, dtype=torch.int32)
    ref_locs = torch.full((bs * width,), -99, device=device, dtype=torch.int64)
    ref_starts = torch.empty(bs, device=device, dtype=torch.int64)
    ref_backend = SimpleNamespace(
        draft_write_locations_uniform=lambda out, starts_in, num_toks: (
            compute_out_cache_loc_uniform(
                out_cache_loc_ptr=out,
                uniform_input_length=num_toks,
                cache_start=starts_in,
                page_table=page_table,
                page_size=page_size,
            )
        )
    )
    types.MethodType(AttentionBackend.draft_decode_cache_prep, ref_backend)(
        req_pool_indices=req_pool_indices,
        valid_cache_lengths=valid_cache_lengths,
        accept_lengths=accept_lengths,
        positions=positions,
        draft_seq_lens=ref_seq_lens,
        starts_buf=ref_starts,
        out_cache_loc=ref_locs,
        num_tokens=width,
    )

    # Fused kernel
    got_seq_lens = torch.empty(bs, device=device, dtype=torch.int32)
    got_locs = torch.full((bs * width,), -99, device=device, dtype=torch.int64)
    dflash_decode_cache_prep(
        req_pool_indices=req_pool_indices,
        valid_cache_lengths=valid_cache_lengths,
        accept_lengths=accept_lengths,
        positions=positions,
        page_table=page_table,
        draft_seq_lens=got_seq_lens,
        out_cache_loc=got_locs,
        uniform_input_length=width,
        page_size=page_size,
    )

    torch.testing.assert_close(got_seq_lens, ref_seq_lens, rtol=0, atol=0)
    torch.testing.assert_close(got_locs, ref_locs, rtol=0, atol=0)


def test_dflash_decode_cache_prep_no_width_or_max_pages_recompile():
    device = "cuda"
    page_size = 64
    req_pool_indices = torch.arange(4, device=device, dtype=torch.int64)
    valid_cache_lengths = torch.zeros(16, device=device, dtype=torch.int32)
    accept_lengths = torch.ones(4, device=device, dtype=torch.int32)
    positions = torch.arange(64, device=device, dtype=torch.int64)
    draft_seq_lens = torch.zeros(4, device=device, dtype=torch.int32)
    out_cache_loc = torch.zeros(64, device=device, dtype=torch.int64)

    table_a = torch.ones((4, 8), device=device, dtype=torch.int32)
    table_b = torch.ones((4, 16), device=device, dtype=torch.int32)

    dflash_decode_cache_prep(
        req_pool_indices=req_pool_indices,
        valid_cache_lengths=valid_cache_lengths,
        accept_lengths=accept_lengths,
        positions=positions[:32],
        page_table=table_a,
        draft_seq_lens=draft_seq_lens,
        out_cache_loc=out_cache_loc[:32],
        uniform_input_length=8,
        page_size=page_size,
    )
    with _kernel_test_utils().assert_no_triton_compile(dflash_decode_cache_prep_kernel):
        dflash_decode_cache_prep(
            req_pool_indices=req_pool_indices,
            valid_cache_lengths=valid_cache_lengths,
            accept_lengths=accept_lengths,
            positions=positions[:64],
            page_table=table_b,
            draft_seq_lens=draft_seq_lens,
            out_cache_loc=out_cache_loc[:64],
            uniform_input_length=16,
            page_size=page_size,
        )


def test_dflash_decode_cache_prep_eager_and_graph_replay_bitwise_equal():
    """Eager decode and CUDA-graph decode share dflash_decode_cache_prep and
    produce bitwise-equal draft_seq_lens and out_cache_loc."""
    device = "cuda"
    bs, width, page_size, max_pages = 4, 8, 64, 8
    req_pool_indices = torch.tensor([1, 5, 2, 9], device=device, dtype=torch.int64)
    valid_cache_lengths = torch.arange(32, device=device, dtype=torch.int32) * 11
    accept_lengths = torch.tensor([1, 8, 3, 5], device=device, dtype=torch.int32)
    starts = torch.tensor([0, 62, 128, 510], device=device, dtype=torch.int64)
    positions = (
        starts.unsqueeze(1)
        + torch.arange(width, device=device, dtype=torch.int64).unsqueeze(0)
    ).reshape(-1)
    page_table = (
        torch.arange(bs * max_pages, device=device, dtype=torch.int32).view(
            bs, max_pages
        )
        + 10
    )
    page_table[:, 2] = 0

    eager_lens = torch.empty(bs, device=device, dtype=torch.int32)
    eager_locs = torch.full((bs * width,), -99, device=device, dtype=torch.int64)
    dflash_decode_cache_prep(
        req_pool_indices=req_pool_indices,
        valid_cache_lengths=valid_cache_lengths,
        accept_lengths=accept_lengths,
        positions=positions,
        page_table=page_table,
        draft_seq_lens=eager_lens,
        out_cache_loc=eager_locs,
        uniform_input_length=width,
        page_size=page_size,
    )

    graph_lens = torch.empty_like(eager_lens)
    graph_locs = torch.full_like(eager_locs, -99)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dflash_decode_cache_prep(
            req_pool_indices=req_pool_indices,
            valid_cache_lengths=valid_cache_lengths,
            accept_lengths=accept_lengths,
            positions=positions,
            page_table=page_table,
            draft_seq_lens=graph_lens,
            out_cache_loc=graph_locs,
            uniform_input_length=width,
            page_size=page_size,
        )
    graph_lens.fill_(-1)
    graph_locs.fill_(-99)
    graph.replay()
    torch.cuda.synchronize()
    del graph

    assert torch.equal(graph_lens, eager_lens)
    assert torch.equal(graph_locs, eager_locs)
