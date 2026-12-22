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

"""Mixed prefill/verify batches on gfx1250 through the real MHA backend,
layers and registered kernels: in full-attention layers the verify rows of
the decode requests run the paged decode kernel and the prefill chunk the
extend; sliding layers keep every row in the extend. Every row matches a
dense reference."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.platform import ArchVersion, current_platform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

Q_HEADS, KV_HEADS, HEAD_DIM, PAGE_SIZE = 32, 4, 64, 64
WIDTH, CONTEXT = 8, 1 << 16
MAX_BS = 4


@pytest.fixture(scope="module", autouse=True)
def gfx1250():
    platform = current_platform()
    if not platform.is_amd or platform.arch_version != ArchVersion(12, 5):
        pytest.skip("the mixed-batch decode rows are gfx1250's paged decode")


class _Cache:
    """KV storage only; the backend and the kernels stay real."""

    def __init__(self, dtype: torch.dtype, generator: torch.Generator):
        shape = (MAX_BS * CONTEXT, KV_HEADS, HEAD_DIM)
        self.key, self.value = (
            torch.randn(shape, generator=generator, device="cuda").mul_(0.5).to(dtype)
            for _ in range(2)
        )

    def get_key_buffer(self, layer_id):
        return self.key

    def get_value_buffer(self, layer_id):
        return self.value


def _backend(kv_cache_dtype: torch.dtype, max_bs: int):
    from tokenspeed.runtime.layers.attention.backends.paged.mha import (
        MHAAttnBackend,
    )
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig

    spec = MHAConfig(
        backend_name="mha",
        num_attention_heads=Q_HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        attn_tp_size=1,
    )
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_quant_method="none",
        context_len=CONTEXT,
        max_bs=max_bs,
        max_resident_requests=max_bs,
        speculative_num_draft_tokens=WIDTH,
        is_draft=False,
        draft_block_decode=False,
        components=(spec,),
    )
    return MHAAttnBackend(config, spec, kernel_page_size=PAGE_SIZE)


@pytest.mark.parametrize("kv_cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("window", [-1, 511])
@pytest.mark.parametrize(
    "chunk,prefix,decode_lengths",
    [
        # A chunk over a cached prefix with three verify requests, one far
        # longer than the rest; a fresh chunk with one verify request.
        (192, 4000, [9000, 600, 30000]),
        (65, 0, [5000]),
    ],
)
def test_mixed_batch_verify_rows_match_reference(
    kv_cache_dtype, window, chunk, prefix, decode_lengths
):
    from tokenspeed_kernel.numerics.torch.attention.mha import (
        torch_dense_attention,
    )

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    backend = _backend(kv_cache_dtype, MAX_BS)
    layer = PagedAttention(
        Q_HEADS,
        HEAD_DIM,
        HEAD_DIM**-0.5,
        KV_HEADS,
        0,
        sliding_window_size=window,
        rotary_emb=None,
        qk_norm=None,
    )
    generator = torch.Generator(device="cuda").manual_seed(chunk)
    cache = _Cache(kv_cache_dtype, generator)
    pages = CONTEXT // PAGE_SIZE
    page_table = (
        torch.randperm(MAX_BS * pages, generator=generator, device="cuda")
        .to(torch.int32)
        .view(MAX_BS, pages)
    )
    bs = 1 + len(decode_lengths)
    lengths = [prefix + chunk] + decode_lengths
    queries = torch.tensor([chunk], dtype=torch.int32)
    prefixes = torch.tensor([prefix], dtype=torch.int32)
    backend.init_forward_metadata(
        bs,
        1,
        torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        page_table[:bs],
        ForwardMode.MIXED,
        extend_seq_lens=queries.cuda(),
        extend_seq_lens_cpu=queries,
        extend_prefix_lens=prefixes.cuda(),
        extend_prefix_lens_cpu=prefixes,
        extend_with_prefix=prefix > 0,
        query_shard=None,
        page_table_cpu=None,
    )
    query_lengths = [chunk] + [WIDTH] * len(decode_lengths)
    q = torch.randn(
        sum(query_lengths), Q_HEADS, HEAD_DIM, generator=generator, device="cuda"
    ).bfloat16()
    kv = torch.empty(sum(query_lengths), KV_HEADS, HEAD_DIM, device="cuda")
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        output = backend.forward_extend(q, kv, kv, layer, None, cache, bs)
        torch.cuda.synchronize()
    kernels = {
        event.name.split(".")[0]
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    }
    assert "gluon_mha_extend_paged_gfx1250" in kernels
    assert ("gluon_mha_decode_paged_gfx1250" in kernels) == (window < 0)

    # The kernels read the cache in its own format, and FP8 queries as cast.
    q_ref = q.to(kv_cache_dtype).float()
    key = cache.key.float().view(-1, PAGE_SIZE, KV_HEADS, HEAD_DIM)
    value = cache.value.float().view(-1, PAGE_SIZE, KV_HEADS, HEAD_DIM)
    output = output.view(-1, Q_HEADS, HEAD_DIM).float()
    cursor = 0
    for request, (length, rows) in enumerate(zip(lengths, query_lengths)):
        table = page_table[request, : -(-length // PAGE_SIZE)].long()
        expected, _ = torch_dense_attention(
            q_ref[cursor : cursor + rows],
            key[table].flatten(0, 1)[:length],
            value[table].flatten(0, 1)[:length],
            scale=HEAD_DIM**-0.5,
            causal_offset=length - rows,
            window_left=window if window >= 0 else None,
            sinks=None,
        )
        got = output[cursor : cursor + rows]
        if kv_cache_dtype == torch.bfloat16:
            torch.testing.assert_close(got, expected, atol=1e-2, rtol=1e-2)
        else:
            torch.testing.assert_close(got, expected, atol=4e-2, rtol=6e-2)
        cursor += rows


def _kernel_test_utils():
    helper = Path(__file__).resolve().parents[2] / "tokenspeed-kernel/test/utils.py"
    spec = importlib.util.spec_from_file_location("kernel_test_utils", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mixed_batch_decode_rows_at_any_row_do_not_compile():
    """The decode rows' page table and lengths start after the extend rows:
    at 4 extends of an odd-width table they are 16-byte aligned, at 1 they
    are not. Serving meets both, so neither may compile the paged decode
    again."""
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.paged_decode import (
        gluon_mha_decode_paged_gfx1250,
        gluon_mha_decode_paged_reduce_gfx1250,
    )

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    max_bs = 6
    backend = _backend(torch.bfloat16, max_bs)
    layer = PagedAttention(
        Q_HEADS,
        HEAD_DIM,
        HEAD_DIM**-0.5,
        KV_HEADS,
        0,
        sliding_window_size=-1,
        rotary_emb=None,
        qk_norm=None,
    )
    generator = torch.Generator(device="cuda").manual_seed(3)
    cache = _Cache(torch.bfloat16, generator)
    # One column past the pages, as a serving table's width need not be a
    # multiple of 4.
    width = CONTEXT // PAGE_SIZE + 1
    page_table = torch.randint(
        0,
        MAX_BS * (CONTEXT // PAGE_SIZE),
        (max_bs, width),
        generator=generator,
        device="cuda",
        dtype=torch.int32,
    )

    def mixed(extends: int):
        chunk, prefix, decode_length = 64, 1000, 7000
        bs = max_bs
        lengths = [prefix + chunk] * extends + [decode_length] * (bs - extends)
        queries = torch.full((extends,), chunk, dtype=torch.int32)
        prefixes = torch.full((extends,), prefix, dtype=torch.int32)
        backend.init_forward_metadata(
            bs,
            extends,
            torch.tensor(lengths, dtype=torch.int32, device="cuda"),
            page_table,
            ForwardMode.MIXED,
            extend_seq_lens=queries.cuda(),
            extend_seq_lens_cpu=queries,
            extend_prefix_lens=prefixes.cuda(),
            extend_prefix_lens_cpu=prefixes,
            extend_with_prefix=True,
            query_shard=None,
            page_table_cpu=None,
        )
        rows = extends * chunk + (bs - extends) * WIDTH
        q = torch.randn(
            rows, Q_HEADS, HEAD_DIM, generator=generator, device="cuda"
        ).bfloat16()
        kv = torch.empty(rows, KV_HEADS, HEAD_DIM, device="cuda")
        backend.forward_extend(q, kv, kv, layer, None, cache, bs)
        torch.cuda.synchronize()

    # The decode rows start at table byte 4 * 4 * width (a multiple of 16)
    # and lengths byte 16.
    mixed(4)
    with _kernel_test_utils().assert_no_triton_compile(
        gluon_mha_decode_paged_gfx1250, gluon_mha_decode_paged_reduce_gfx1250
    ):
        # At table byte 4 * width and lengths byte 4.
        mixed(1)
