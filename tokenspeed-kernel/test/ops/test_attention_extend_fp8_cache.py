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

"""Portable Triton MHA extend over a unit-scale FP8 paged KV cache."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention.mha import mha_extend_with_kvcache

if not torch.cuda.is_available():
    pytest.skip("a GPU is required", allow_module_level=True)

PAGE = 64
NUM_Q_HEADS = 32
NUM_KV_HEADS = 4
HEAD_DIM = 64
KERNEL = "triton_mha_extend_with_kvcache"


def _problem(kv_lens, q_lens, dtype, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    pages_per = [-(-n // PAGE) for n in kv_lens]
    num_pages = sum(pages_per) + 3
    shape = (num_pages, PAGE, NUM_KV_HEADS, HEAD_DIM)
    k_cache = torch.randn(shape, device="cuda", generator=generator).to(dtype)
    v_cache = torch.randn(shape, device="cuda", generator=generator).to(dtype)
    # Scattered pages, and a table wider than the longest request.
    order = torch.randperm(num_pages, device="cuda", generator=generator).int()
    page_table = torch.zeros(
        (len(kv_lens), max(pages_per) + 2), dtype=torch.int32, device="cuda"
    )
    start = 0
    for row, count in enumerate(pages_per):
        page_table[row, :count] = order[start : start + count]
        start += count
    q = torch.randn(
        sum(q_lens), NUM_Q_HEADS, HEAD_DIM, device="cuda", generator=generator
    ).to(dtype)
    cu_q = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], device="cuda")
    cu_kv = torch.tensor([0, *torch.tensor(kv_lens).cumsum(0).tolist()], device="cuda")
    lens = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    return q, k_cache, v_cache, page_table, cu_q.int(), cu_kv.int(), lens


def _reference(q, k_cache, v_cache, page_table, kv_lens, q_lens, window_left):
    """Causal attention in FP32 over the cache's own (FP8) values."""
    group = NUM_Q_HEADS // NUM_KV_HEADS
    outputs = []
    start = 0
    for row, (kv_len, q_len) in enumerate(zip(kv_lens, q_lens)):
        pages = page_table[row, : -(-kv_len // PAGE)].long()
        k = k_cache[pages].reshape(-1, NUM_KV_HEADS, HEAD_DIM)[:kv_len].float()
        v = v_cache[pages].reshape(-1, NUM_KV_HEADS, HEAD_DIM)[:kv_len].float()
        k = k.repeat_interleave(group, 1)
        v = v.repeat_interleave(group, 1)
        rows = q[start : start + q_len].float()
        start += q_len
        scores = torch.einsum("qhd,nhd->hqn", rows, k) * HEAD_DIM**-0.5
        q_pos = torch.arange(kv_len - q_len, kv_len, device="cuda")[:, None]
        k_pos = torch.arange(kv_len, device="cuda")[None, :]
        visible = k_pos <= q_pos
        if window_left >= 0:
            visible &= q_pos <= k_pos + window_left
        scores = scores.masked_fill(~visible, float("-inf"))
        outputs.append(torch.einsum("hqn,nhd->qhd", scores.softmax(-1), v))
    return torch.cat(outputs)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("window_left", [-1, 2047])
def test_fp8_cache_extend_matches_reference_in_bf16(dtype, window_left) -> None:
    # A long prefill chunk on a cached prefix, a fresh request, and a short
    # suffix on a long prefix (Muse Spark sliding and full layers).
    kv_lens, q_lens = [3000, 700, 5000], [1600, 700, 64]
    q, k_cache, v_cache, page_table, cu_q, cu_kv, lens = _problem(
        kv_lens, q_lens, dtype, seed=7
    )
    out = mha_extend_with_kvcache(
        q=q,
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=lens,
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(kv_lens),
        is_causal=True,
        window_left=window_left,
        override=KERNEL,
    )
    assert out.dtype == torch.bfloat16
    expected = _reference(q, k_cache, v_cache, page_table, kv_lens, q_lens, window_left)
    # FP32 accumulation over the FP8 values, BF16 products and output.
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)


def test_fp8_cache_rejects_a_16bit_query() -> None:
    q, k_cache, v_cache, page_table, cu_q, cu_kv, lens = _problem(
        [128], [64], torch.float8_e4m3fn, seed=1
    )
    with pytest.raises(ValueError, match="FP8 query"):
        mha_extend_with_kvcache(
            q=q.to(torch.bfloat16),
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=lens,
            max_seqlen_q=64,
            max_seqlen_k=128,
            is_causal=True,
            override=KERNEL,
        )
