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

"""bitwise equality & no-recompile for embedding_weightless_rmsnorm."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.layernorm import (
    embedding_weightless_rmsnorm,
    weightless_rmsnorm,
)
from tokenspeed_kernel.ops.layernorm._triton.weightless import (
    _embedding_weightless_rmsnorm_kernel,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("num_tokens", [1, 2, 8, 16, 64])
@pytest.mark.parametrize("hidden_size", [128, 8192])
def test_embedding_weightless_rmsnorm_bitwise_gpu(num_tokens: int, hidden_size: int):
    from tokenspeed_kernel.ops.embedding import vocab_shard_embedding

    vocab_size = 512
    eps = 1e-6
    gen = torch.Generator(device="cpu").manual_seed(500 + num_tokens + hidden_size)
    weight = torch.randn(
        (vocab_size, hidden_size), generator=gen, dtype=torch.bfloat16
    ).cuda()
    ids = torch.randint(
        -4, vocab_size + 4, (num_tokens,), generator=gen, dtype=torch.int32
    )
    ids[0] = -1
    if num_tokens >= 2:
        ids[-1] = vocab_size + 2
    ids = ids.cuda()

    ref_emb = vocab_shard_embedding(
        weight, ids, (0, vocab_size), 0, (vocab_size, vocab_size)
    )
    ref = weightless_rmsnorm(ref_emb, eps, torch.float32)
    got = embedding_weightless_rmsnorm(
        ids,
        weight,
        vocab_start=0,
        vocab_end=vocab_size,
        eps=eps,
        out_dtype=torch.float32,
    )
    assert torch.equal(got, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_embedding_weightless_rmsnorm_no_recompile_gpu():
    from test.utils import assert_no_triton_compile

    vocab_size = 256
    hidden_size = 8192
    weight = torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16, device="cuda")
    ids1 = torch.zeros((8,), dtype=torch.int32, device="cuda")
    embedding_weightless_rmsnorm(
        ids1,
        weight,
        vocab_start=0,
        vocab_end=vocab_size,
        eps=1e-6,
        out_dtype=torch.float32,
    )
    with assert_no_triton_compile(_embedding_weightless_rmsnorm_kernel):
        for n in (1, 2, 16, 64):
            ids = torch.arange(n, dtype=torch.int32, device="cuda") % vocab_size
            embedding_weightless_rmsnorm(
                ids,
                weight,
                vocab_start=0,
                vocab_end=vocab_size,
                eps=1e-6,
                out_dtype=torch.float32,
            )


def test_kernel_registered_cpu():
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    for dt in (torch.bfloat16, torch.float16, torch.float32):
        k = select_kernel(
            "layernorm",
            "embedding_weightless_rmsnorm",
            format_signature(weight=dense_tensor_format(dt)),
        )
        assert k is not None
