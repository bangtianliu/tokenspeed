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

"""gfx1250 paged MHA decode: sliding and full attention, causal verify rows,
BF16 and FP8, against a dense torch reference."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx1250.attention.mha import (  # noqa: E402
    paged_decode,
)

PAGE = 64
from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.paged_decode import (  # noqa: E402
    launch_gluon_mha_decode_paged_gfx1250,
)

# Arrival counters every fused-merge launch of this module shares; each launch
# must leave them zeroed.
_COUNTERS = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")


# The launcher's choice, before the fixture below pins it.
_MERGES_IN_DECODE = paged_decode.merges_in_decode


@pytest.fixture(autouse=True, params=["separate", "fused"])
def merge(request, monkeypatch):
    """Run every case with the splits merged in a second launch and in the
    decode launch; the launcher otherwise picks by work-groups per split."""
    fused = request.param == "fused"
    monkeypatch.setattr(paged_decode, "merges_in_decode", lambda *_: fused)
    return request.param


def _decode(*args, **kwargs):
    out = launch_gluon_mha_decode_paged_gfx1250(*args, **kwargs, counters=_COUNTERS)
    torch.cuda.synchronize()
    assert int(torch.count_nonzero(_COUNTERS)) == 0
    return out


def _make(seq_lens, q_len, num_q_heads, num_kv_heads, head_dim, dtype, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    pages_per = max((max(seq_lens) + PAGE - 1) // PAGE, 1)
    num_pages = len(seq_lens) * pages_per + 3
    shape = (num_pages, PAGE, num_kv_heads, head_dim)
    k_cache = torch.randn(shape, device="cuda", generator=generator)
    v_cache = torch.randn(shape, device="cuda", generator=generator)
    q = torch.randn(
        len(seq_lens) * q_len, num_q_heads, head_dim, device="cuda", generator=generator
    )
    # Scattered pages, and a table wider than the longest request.
    order = torch.randperm(num_pages, device="cuda", generator=generator)
    page_table = torch.zeros(
        (len(seq_lens), pages_per + 5), dtype=torch.int32, device="cuda"
    )
    page_table[:, :pages_per] = order[: len(seq_lens) * pages_per].view(-1, pages_per)
    return (
        q.to(dtype),
        k_cache.to(dtype),
        v_cache.to(dtype),
        page_table,
        torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
    )


def _reference(q, k_cache, v_cache, page_table, seq_lens, q_len, window_left):
    """Dense FP32 attention of each row over the keys it sees."""
    num_q_heads, head_dim = q.shape[1], q.shape[2]
    group = num_q_heads // k_cache.shape[2]
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    for request, seq_len in enumerate(seq_lens.tolist()):
        pages = page_table[request, : (seq_len + PAGE - 1) // PAGE].long()
        keys = k_cache[pages].float().reshape(-1, k_cache.shape[2], head_dim)[:seq_len]
        values = (
            v_cache[pages].float().reshape(-1, v_cache.shape[2], head_dim)[:seq_len]
        )
        for t in range(q_len):
            end = max(seq_len - (q_len - 1 - t), 0)
            start = max(end - (window_left + 1), 0) if window_left >= 0 else 0
            if end == start:
                continue
            row = q[request * q_len + t].float()  # [heads, dim]
            k = keys[start:end].repeat_interleave(group, dim=1)  # [n, heads, dim]
            v = values[start:end].repeat_interleave(group, dim=1)
            logits = torch.einsum("hd,nhd->hn", row, k) * head_dim**-0.5
            out[request * q_len + t] = torch.einsum("hn,nhd->hd", logits.softmax(-1), v)
    return out


CASES = [
    # (seq_lens, q_len, window_left): Muse Spark sliding and full layers, one
    # decode row or a verify chain of 8, ragged lengths, a window past the
    # context, and a request shorter than its chain.
    pytest.param([5000], 1, 2047, id="sliding-q1"),
    pytest.param([5000, 1234], 8, 2047, id="sliding-q8-ragged"),
    pytest.param([700], 3, 2047, id="sliding-window-covers-context"),
    pytest.param([9000], 1, -1, id="full-q1"),
    pytest.param([9000, 65], 8, -1, id="full-q8-ragged"),
    pytest.param([4, 300], 8, -1, id="full-chain-longer-than-request"),
]


@pytest.mark.parametrize("seq_lens,q_len,window_left", CASES)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_paged_decode_bf16_matches_reference(seq_lens, q_len, window_left, head_dim):
    # Muse Spark at attention TP4: 32 query heads over 4 KV heads.
    q, k_cache, v_cache, page_table, lens = _make(
        seq_lens, q_len, 32, 4, head_dim, torch.bfloat16, seed=len(seq_lens) * q_len
    )
    out = _decode(
        q,
        k_cache,
        v_cache,
        page_table,
        lens,
        max(seq_lens),
        q_len,
        window_left,
        None,
    )
    expected = _reference(q, k_cache, v_cache, page_table, lens, q_len, window_left)
    torch.cuda.synchronize()
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("seq_lens,q_len,window_left", CASES[:2] + CASES[3:5])
def test_paged_decode_fp8_matches_reference(seq_lens, q_len, window_left):
    q, k_cache, v_cache, page_table, lens = _make(
        seq_lens, q_len, 32, 4, 64, torch.float8_e4m3fn, seed=7
    )
    out = _decode(
        q, k_cache, v_cache, page_table, lens, max(seq_lens), q_len, window_left, None
    )
    expected = _reference(q, k_cache, v_cache, page_table, lens, q_len, window_left)
    torch.cuda.synchronize()
    assert out.dtype == torch.bfloat16
    # The probabilities enter the PV product as E4M3 (3 mantissa bits).
    torch.testing.assert_close(out.float(), expected, atol=4e-2, rtol=6e-2)


def test_repeated_calls_are_bitwise_identical():
    """Splits merge in a fixed order, so reruns on the same inputs match bit
    for bit; a decode that varies here breaks greedy generation."""
    q, k_cache, v_cache, page_table, lens = _make(
        [20, 168, 1000, 8000], 1, 32, 4, 64, torch.bfloat16, seed=5
    )
    first = _decode(q, k_cache, v_cache, page_table, lens, 32768, 1, -1, None)
    for _ in range(20):
        again = _decode(q, k_cache, v_cache, page_table, lens, 32768, 1, -1, None)
        assert torch.equal(first, again)


def test_split_count_does_not_change_the_result():
    """Any split count gives the same rows (up to merge rounding), so a graph
    captured at one length stays correct as the context grows."""
    q, k_cache, v_cache, page_table, lens = _make(
        [6000, 3000], 8, 32, 4, 64, torch.bfloat16, seed=3
    )
    short = _decode(q, k_cache, v_cache, page_table, lens, 64, 8, -1, None)
    long = _decode(q, k_cache, v_cache, page_table, lens, 1 << 20, 8, -1, None)
    torch.testing.assert_close(short, long, atol=8e-3, rtol=8e-3)


SHARED_PAGE_CASES = [
    # (seq_lens, q_len, window_left): 8 folded rows on one wave, 24 on two
    # (a partly empty row block), 64 on four, and 128 on two row blocks of
    # four waves.
    pytest.param([9000, 65], 1, -1, id="rows8"),
    pytest.param([5000, 1234], 3, 2047, id="rows24-sliding"),
    pytest.param([9000, 65], 8, -1, id="rows64"),
    pytest.param([4, 3000], 16, -1, id="rows128-chain-longer-than-request"),
]


@pytest.mark.parametrize("seq_lens,q_len,window_left", SHARED_PAGE_CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_work_groups_sharing_pages_match_reference(
    monkeypatch, seq_lens, q_len, window_left, dtype
):
    """Long batches run work-groups whose waves share each page in LDS;
    force that path on short batches."""
    monkeypatch.setattr(paged_decode, "_SHARED_PAGE_MIN_PAGES", 0)
    q, k_cache, v_cache, page_table, lens = _make(
        seq_lens, q_len, 32, 4, 64, dtype, seed=q_len
    )
    out = _decode(
        q, k_cache, v_cache, page_table, lens, max(seq_lens), q_len, window_left, None
    )
    expected = _reference(q, k_cache, v_cache, page_table, lens, q_len, window_left)
    torch.cuda.synchronize()
    if dtype == torch.bfloat16:
        torch.testing.assert_close(out.float(), expected, atol=1e-2, rtol=1e-2)
    else:
        torch.testing.assert_close(out.float(), expected, atol=4e-2, rtol=6e-2)
    for _ in range(10):
        again = _decode(
            q, k_cache, v_cache, page_table, lens, max(seq_lens), q_len,
            window_left, None,
        )  # fmt: skip
        assert torch.equal(out, again)


RAGGED_FULL_CASES = [
    # (seq_lens, max_seqlen_k): request counts that are and are not multiples
    # of the XCDs, one long request among short ones, and the context limit
    # as the bound, which sizes the most splits.
    pytest.param([300, 9000, 65, 1500, 40, 7000, 2000, 640], 9000, id="r8"),
    pytest.param([20000, 100, 3000], 1 << 20, id="r3-limit"),
    pytest.param([5000] * 3 + [12000] + [70] * 12, 12000, id="r16"),
]


@pytest.mark.parametrize("seq_lens,max_seqlen_k", RAGGED_FULL_CASES)
def test_full_layer_ragged_batches_match_reference(monkeypatch, seq_lens, max_seqlen_k):
    """Full layers order each request's splits along the program ids; every
    (request, row block, split) still runs once, over its own keys."""
    monkeypatch.setattr(paged_decode, "_SHARED_PAGE_MIN_PAGES", 0)
    q, k_cache, v_cache, page_table, lens = _make(
        seq_lens, 8, 32, 4, 64, torch.bfloat16, seed=len(seq_lens)
    )
    out = _decode(q, k_cache, v_cache, page_table, lens, max_seqlen_k, 8, -1, None)
    expected = _reference(q, k_cache, v_cache, page_table, lens, 8, -1)
    torch.testing.assert_close(out.float(), expected, atol=1e-2, rtol=1e-2)
    for _ in range(5):
        again = _decode(
            q, k_cache, v_cache, page_table, lens, max_seqlen_k, 8, -1, None
        )
        assert torch.equal(out, again)


def test_full_layers_split_deeper_than_sliding_layers():
    # Muse Spark TP4 verify on 256 CUs: four KV heads of one four-wave row
    # block a request, a 1M-key bound.
    pages = (1 << 20) // PAGE + 1
    full = [
        paged_decode.select_kv_splits(r, 4, pages, 256, 4, full_layer=True)
        for r in (1, 2, 3, 4, 16)
    ]
    sliding = [
        paged_decode.select_kv_splits(r, 4, pages, 256, 4, full_layer=False)
        for r in (1, 2, 3, 4, 16)
    ]
    # Full layers round down to a power of two: 3 requests take 64, not 86.
    assert full == [128, 128, 64, 64, 16]
    assert sliding == [128, 64, 43, 32, 8]
    # One-wave work-groups keep their depth.
    assert paged_decode.select_kv_splits(4, 4, pages, 256, 1, full_layer=True) == 64


def test_merge_moves_into_the_decode_launch_with_few_splits_per_work_group():
    # Muse Spark TP4 verify, 16 work-groups a request: one request merges in
    # the decode launch at 2 splits, not 3; four requests up to 8 splits.
    assert _MERGES_IN_DECODE(16, 2)
    assert not _MERGES_IN_DECODE(16, 3)
    assert _MERGES_IN_DECODE(64, 8)
    assert not _MERGES_IN_DECODE(64, 9)


def test_wave_count_follows_the_batch_pages():
    # Muse Spark TP4 verify: 8 rows x 8 heads of a KV group.
    assert paged_decode.select_waves(64, 33) == 1
    assert paged_decode.select_waves(64, 2220) == 4
    assert paged_decode.select_waves(24, 2220) == 2
    assert paged_decode.select_waves(8, 2220) == 1
    assert paged_decode.select_waves(128, 2220) == 4


def test_lengths_and_table_widths_do_not_recompile():
    q, k_cache, v_cache, page_table, lens = _make(
        [3000, 100], 8, 32, 4, 64, torch.bfloat16, seed=5
    )
    for max_seqlen_k in (3000, 3001):
        out = _decode(
            q, k_cache, v_cache, page_table, lens, max_seqlen_k, 8, 2047, None
        )
    # The split count follows the cached keys; startup warms every reduce.
    paged_decode.warm_gluon_mha_decode_paged_reduce_gfx1250(out, None, None)
    with assert_no_triton_compile(
        paged_decode.gluon_mha_decode_paged_gfx1250,
        paged_decode.gluon_mha_decode_paged_reduce_gfx1250,
    ):
        for seq_lens, width, max_seqlen_k in (
            ([5000, 17], 90, 5000),
            ([64, 64], 3, 64),
            ([20000, 1], 400, 20000),
        ):
            q2, k2, v2, table, lens2 = _make(
                seq_lens, 8, 32, 4, 64, torch.bfloat16, seed=width
            )
            wide = torch.zeros((2, width), dtype=torch.int32, device="cuda")
            wide[:, : table.shape[1]] = table[:, :width]
            _decode(q2, k2, v2, wide, lens2, max_seqlen_k, 8, 2047, None)


@pytest.mark.parametrize("q_len,window_left", [(1, 2047), (8, 2047), (8, -1)])
def test_decode_api_selects_paged_decode(q_len, window_left):
    """Muse Spark's decode and verify calls, through the public API."""
    from tokenspeed_kernel.ops.attention.mha import (
        _decode_selection,
        mha_decode_with_kvcache,
    )
    from tokenspeed_kernel.selection import select_kernel

    q, k_cache, v_cache, page_table, lens = _make(
        [4000, 2500], q_len, 32, 4, 64, torch.bfloat16, seed=11
    )
    signature, _, traits = _decode_selection(
        q, k_cache, v_cache, q_len, window_left, 0, 0.0, None, False,
        None, None, None, None, False,
    )  # fmt: skip
    kernel = select_kernel(
        "attention", "mha_decode_with_kvcache", signature, traits=traits
    )
    assert kernel.name == "gluon_mha_decode_paged_gfx1250"
    out = mha_decode_with_kvcache(
        q,
        k_cache,
        v_cache,
        page_table,
        lens,
        4000,
        q_len,
        window_left=window_left,
        block_draft=False,
    )
    expected = _reference(q, k_cache, v_cache, page_table, lens, q_len, window_left)
    torch.testing.assert_close(out.float(), expected, atol=1e-2, rtol=1e-2)


def test_unsupported_arguments_are_rejected():
    from tokenspeed_kernel.registry import KernelRegistry

    impl = KernelRegistry.get().get_impl("gluon_mha_decode_paged_gfx1250")
    q, k_cache, v_cache, page_table, lens = _make(
        [100], 1, 32, 4, 64, torch.bfloat16, seed=1
    )
    common = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=lens,
        max_seqlen_k=100,
        max_seqlen_q=1,
        window_left=-1,
        sinks=None,
        return_lse=False,
        softmax_scale=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
    )
    with pytest.raises(ValueError, match="logit cap"):
        impl(**{**common, "logit_cap": 30.0})
    with pytest.raises(ValueError, match="block"):
        impl(**{**common, "logit_cap": 0.0, "k_scale": torch.ones(1, device="cuda")})


def _gate(rows, num_q_heads, head_dim, seed):
    """BF16 gate logits as a strided view: the gate columns of a fused
    QKV-gate projection."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    width = num_q_heads * head_dim
    fused = torch.randn(rows, 3 * width, device="cuda", generator=generator)
    return fused.bfloat16()[:, width : 2 * width]


# Per-rank heads of a 128-head model over TP16 / TP8 / TP4 / TP2: the separate
# op's Triton layout holds 4 / 8 / 8 / 8 values of a head a lane. Muse Spark
# sliding and full layers, one decode row and a verify chain of 8; 64 requests
# of 8 rows check 4k to 32k heads, since a head's sum of squares rounds
# differently in another order only rarely.
@pytest.mark.parametrize("num_q_heads", [8, 16, 32, 64])
@pytest.mark.parametrize(
    "seq_lens,q_len,window_left",
    [
        pytest.param([5000, 1234] * 32, 8, 2047, id="sliding-q8"),
        pytest.param([9000, 65] * 32, 8, -1, id="full-q8"),
        pytest.param([3000] * 64, 1, -1, id="full-q1"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_output_gate_is_bitwise_to_the_separate_gated_norm(
    num_q_heads, seq_lens, q_len, window_left, dtype
):
    """With output_gate, the merge stores weightless_rmsnorm_gated_sigmoid of
    the decode output bit for bit, and stores the same bits on every run."""
    from tokenspeed_kernel.ops.layernorm import weightless_rmsnorm_gated_sigmoid

    q, k_cache, v_cache, page_table, lens = _make(
        seq_lens, q_len, num_q_heads, num_q_heads // 8, 64, dtype, seed=num_q_heads
    )
    rows = q.shape[0]
    gate = _gate(rows, num_q_heads, 64, seed=q_len)
    args = (q, k_cache, v_cache, page_table, lens, max(seq_lens), q_len, window_left)
    plain = _decode(*args, None)
    expected = weightless_rmsnorm_gated_sigmoid(
        plain.view(rows, -1), gate, num_q_heads, 64, 1e-5, False
    )
    gated = _decode(*args, None, gate, 1e-5)
    assert gated.dtype == torch.bfloat16
    assert torch.equal(gated.view(rows, -1), expected)
    for _ in range(3):
        again = _decode(*args, None, gate, 1e-5)
        assert torch.equal(gated, again)


def test_decode_api_gates_in_the_paged_merge(merge):
    """Muse Spark's verify call with its output gate runs no separate gated
    norm through the public API, and matches the ungated call followed by it."""
    from tokenspeed_kernel.ops.attention.mha import mha_decode_with_kvcache
    from tokenspeed_kernel.ops.layernorm import weightless_rmsnorm_gated_sigmoid
    from torch.profiler import ProfilerActivity, profile

    q, k_cache, v_cache, page_table, lens = _make(
        [4000, 2500], 8, 32, 4, 64, torch.float8_e4m3fn, seed=13
    )
    rows = q.shape[0]
    gate = _gate(rows, 32, 64, seed=14)
    common = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=lens,
        max_seqlen_k=4000,
        max_seqlen_q=8,
        window_left=2047,
        block_draft=False,
    )
    expected = weightless_rmsnorm_gated_sigmoid(
        mha_decode_with_kvcache(**common).reshape(rows, -1), gate, 32, 64, 1e-6, False
    )
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        gated = mha_decode_with_kvcache(
            **common, output_gate=gate, output_gate_eps=1e-6
        )
        torch.cuda.synchronize()
    assert torch.equal(gated.reshape(rows, -1), expected)
    names = [event.name for event in prof.events()]
    merged_separately = any(
        "gluon_mha_decode_paged_reduce_gfx1250" in name for name in names
    )
    assert merged_separately == (merge == "separate")
    assert not any("gated_sigmoid" in name for name in names)


def test_gate_strides_do_not_recompile():
    q, k_cache, v_cache, page_table, lens = _make(
        [3000, 100], 8, 32, 4, 64, torch.bfloat16, seed=5
    )
    args = (q, k_cache, v_cache, page_table, lens, 3000, 8, 2047, None)
    _decode(*args, _gate(16, 32, 64, seed=1), 1e-5)
    with assert_no_triton_compile(
        paged_decode.gluon_mha_decode_paged_gfx1250,
        paged_decode.gluon_mha_decode_paged_reduce_gfx1250,
    ):
        wide = torch.randn(16, 5 * 32 * 64, device="cuda").bfloat16()[:, 7 * 64 :][
            :, : 32 * 64
        ]
        _decode(*args, wide, 1e-5)


def test_malformed_output_gate_is_rejected():
    q, k_cache, v_cache, page_table, lens = _make(
        [100], 1, 32, 4, 64, torch.bfloat16, seed=1
    )
    args = (q, k_cache, v_cache, page_table, lens, 100, 1, -1, None)
    with pytest.raises(ValueError, match="come together"):
        _decode(*args, _gate(1, 32, 64, seed=2), None)
    with pytest.raises(ValueError, match="output_gate must be BF16"):
        _decode(*args, _gate(1, 32, 64, seed=2).float(), 1e-5)


def _partials(rows, num_splits, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    mid_o = torch.randn(rows, 32, num_splits, 64, device="cuda", generator=g)
    mid_lse = torch.randn(rows, 32, num_splits, device="cuda", generator=g) * 4
    mid_lse[0, 0] = float("-inf")  # a row that sees no key
    mid_lse[1, 1, 1:] = float("-inf")  # a row only the first split sees
    return mid_o, mid_lse


def _reduce(mid_o, mid_lse, gate, block_s=None):
    output = torch.empty(mid_o.shape[0], 32, 64, device="cuda").bfloat16()

    def launch(kernel, grid, *args, **kwargs):
        if block_s is not None:
            kwargs["BLOCK_S"] = block_s
        kernel[grid](*args, **kwargs)

    paged_decode.run_gluon_mha_decode_paged_reduce_gfx1250(
        mid_o, mid_lse, output, gate, 1e-6 if gate is not None else None, launch=launch
    )
    return output


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("num_splits", [2, 4, 5, 16, 17, 33, 65, 128, 200, 512])
def test_reduce_width_keeps_the_merge_bitwise(num_splits, gated):
    """The reduce pads the splits to the narrowest block that holds them; its
    merge is bitwise the one of the widest block."""
    # Enough rows that a rounding difference shows: at a 16-split block, 2 of
    # 128 x 32 x 64 values were 1 ULP off.
    mid_o, mid_lse = _partials(256, num_splits, seed=num_splits)
    gate = _gate(256, 32, 64, seed=3) if gated else None
    narrow = _reduce(mid_o, mid_lse, gate)
    wide = _reduce(mid_o, mid_lse, gate, block_s=paged_decode._REDUCE_BLOCK_S)
    assert torch.equal(narrow.view(torch.int16), wide.view(torch.int16))
    if not gated:
        # A row no split sees merges to 0.
        assert torch.equal(narrow[0, 0].float(), torch.zeros(64, device="cuda"))


@pytest.mark.parametrize("gated", [False, True])
def test_warmed_reduce_compiles_for_no_split_count(gated):
    gate = _gate(4, 32, 64, seed=4) if gated else None
    out = torch.empty(4, 32, 64, device="cuda").bfloat16()
    paged_decode.warm_gluon_mha_decode_paged_reduce_gfx1250(
        out, gate, 1e-6 if gated else None
    )
    with assert_no_triton_compile(paged_decode.gluon_mha_decode_paged_reduce_gfx1250):
        for num_splits in (2, 3, 5, 15, 16, 17, 31, 32, 48, 64, 65, 100, 128, 129, 512):
            _reduce(*_partials(4, num_splits, seed=num_splits), gate)
