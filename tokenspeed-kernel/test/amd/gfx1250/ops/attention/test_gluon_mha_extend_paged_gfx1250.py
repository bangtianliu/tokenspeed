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
"""gfx1250 paged MHA extend: new rows over a paged prefix, causal and sliding,
BF16 and FP8, against a dense torch reference."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from tokenspeed_kernel.ops.attention.mha import (  # noqa: E402
    mha_extend_with_kvcache,
)
from tokenspeed_kernel_amd.ops.gfx1250.attention.mha import (  # noqa: E402
    paged_decode,
    paged_extend,
)
from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.paged_extend import (  # noqa: E402
    launch_gluon_mha_extend_paged_gfx1250,
)

PAGE = 64


def _make(seq_lens, q_lens, num_q_heads, num_kv_heads, head_dim, dtype, seed):
    """Scattered pages under a page table wider than any request needs."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    pages_per = [-(-n // PAGE) for n in seq_lens]
    num_pages = sum(pages_per) + 3
    shape = (num_pages, PAGE, num_kv_heads, head_dim)
    k_cache = torch.randn(shape, device="cuda", generator=generator).to(dtype)
    v_cache = torch.randn(shape, device="cuda", generator=generator).to(dtype)
    order = torch.randperm(num_pages, device="cuda", generator=generator).int()
    page_table = torch.zeros(
        (len(seq_lens), max(pages_per) + 2), dtype=torch.int32, device="cuda"
    )
    start = 0
    for row, count in enumerate(pages_per):
        page_table[row, :count] = order[start : start + count]
        start += count
    q = torch.randn(
        sum(q_lens), num_q_heads, head_dim, device="cuda", generator=generator
    ).to(dtype)
    offsets = [0]
    for q_len in q_lens:
        offsets.append(offsets[-1] + q_len)
    cu_seqlens_q = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    lens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    return q, cu_seqlens_q, k_cache, v_cache, page_table, lens


def _reference(q, k_cache, v_cache, page_table, seq_lens, q_lens, window_left):
    """Dense FP32 attention of each new row over the keys it sees."""
    num_q_heads, head_dim = q.shape[1], q.shape[2]
    group = num_q_heads // k_cache.shape[2]
    outputs = []
    start = 0
    for row, (seq_len, q_len) in enumerate(zip(seq_lens, q_lens)):
        pages = page_table[row, : -(-seq_len // PAGE)].long()
        k = k_cache[pages].flatten(0, 1)[:seq_len].float().repeat_interleave(group, 1)
        v = v_cache[pages].flatten(0, 1)[:seq_len].float().repeat_interleave(group, 1)
        rows = q[start : start + q_len].float()
        start += q_len
        scores = torch.einsum("qhd,nhd->hqn", rows, k) * head_dim**-0.5
        q_pos = torch.arange(seq_len - q_len, seq_len, device="cuda")[:, None]
        k_pos = torch.arange(seq_len, device="cuda")[None, :]
        visible = k_pos <= q_pos
        if window_left >= 0:
            visible &= q_pos <= k_pos + window_left
        scores = scores.masked_fill(~visible, float("-inf"))
        outputs.append(torch.einsum("hqn,nhd->qhd", scores.softmax(-1), v))
    return torch.cat(outputs)


CASES = [
    # (seq_lens, q_lens, window_left): Muse Spark turns (a chunk on a cached
    # prefix), a fresh prompt, a short run on a long prefix, ragged batches,
    # and blocks that straddle a page and the window edge.
    pytest.param([3000, 700, 5000], [1600, 700, 64], -1, id="full-ragged"),
    pytest.param([3000, 700, 5000], [1600, 700, 64], 2047, id="sliding-ragged"),
    pytest.param([9000], [37], -1, id="full-short-run-long-prefix"),
    pytest.param([9000], [37], 100, id="sliding-narrow-window"),
    pytest.param([130], [130], -1, id="full-fresh-prompt"),
    pytest.param([1, 65, 64], [1, 2, 64], -1, id="full-page-edges"),
]


@pytest.mark.parametrize("seq_lens,q_lens,window_left", CASES)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_paged_extend_bf16_matches_reference(seq_lens, q_lens, window_left, head_dim):
    # Muse Spark at attention TP4: 32 query heads over 4 KV heads.
    q, cu_q, k_cache, v_cache, page_table, lens = _make(
        seq_lens, q_lens, 32, 4, head_dim, torch.bfloat16, seed=sum(q_lens)
    )
    out = launch_gluon_mha_extend_paged_gfx1250(
        q, cu_q, k_cache, v_cache, page_table, lens, max(q_lens), max(seq_lens),
        window_left, None,
    )  # fmt: skip
    expected = _reference(
        q, k_cache, v_cache, page_table, seq_lens, q_lens, window_left
    )
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("seq_lens,q_lens,window_left", CASES[:3] + CASES[4:])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_paged_extend_fp8_matches_reference(seq_lens, q_lens, window_left, dtype):
    q, cu_q, k_cache, v_cache, page_table, lens = _make(
        seq_lens, q_lens, 32, 4, 64, dtype, seed=7
    )
    out = launch_gluon_mha_extend_paged_gfx1250(
        q, cu_q, k_cache, v_cache, page_table, lens, max(q_lens), max(seq_lens),
        window_left, None,
    )  # fmt: skip
    expected = _reference(
        q, k_cache, v_cache, page_table, seq_lens, q_lens, window_left
    )
    assert out.dtype == torch.bfloat16
    # The probabilities enter the PV product in the cache's FP8 format, as in
    # the paged decode; E5M2 keeps two mantissa bits.
    tol = 6e-2 if dtype == torch.float8_e4m3fn else 1.2e-1
    torch.testing.assert_close(out.float(), expected, atol=tol, rtol=tol)


def test_key_splits_do_not_change_the_result(monkeypatch):
    """A small grid splits the keys and merges the partials; any split count
    gives the rows a single split does, up to the merge's rounding."""
    q, cu_q, k_cache, v_cache, page_table, lens = _make(
        [20000, 3000], [40, 7], 32, 4, 64, torch.bfloat16, seed=3
    )
    args = (q, cu_q, k_cache, v_cache, page_table, lens, 40, 20000, -1, None)
    split = launch_gluon_mha_extend_paged_gfx1250(*args)
    assert paged_extend.select_extend_splits(2 * 4 * 5, 314, 256, 47 * 32) > 1
    monkeypatch.setattr(paged_extend, "_PROGRAMS_PER_CU", 0)
    single = launch_gluon_mha_extend_paged_gfx1250(*args)
    torch.testing.assert_close(split, single, atol=8e-3, rtol=8e-3)


def test_split_pays_only_beyond_the_merge():
    """Muse Spark TP4 8-row verify: a sliding layer splits its 34 pages for a
    few requests, not for many, whose merge would cost more than the split
    saves; a long full layer still splits at 32 requests."""
    assert paged_extend.select_extend_splits(1 * 4, 34, 256, 1 * 8 * 32) > 1
    assert paged_extend.select_extend_splits(8 * 4, 34, 256, 8 * 8 * 32) > 1
    assert paged_extend.select_extend_splits(16 * 4, 34, 256, 16 * 8 * 32) == 1
    assert paged_extend.select_extend_splits(32 * 4, 34, 256, 32 * 8 * 32) == 1
    assert paged_extend.select_extend_splits(32 * 4, 513, 256, 32 * 8 * 32) > 1


@pytest.mark.parametrize("window_left", [-1, 2047])
@pytest.mark.parametrize("seq_len", [3000, 32768, 131080])
@pytest.mark.parametrize("requests", [1, 4, 8, 16, 32])
def test_verify_batches_match_reference(requests, seq_len, window_left):
    """8-row verify batches over ragged prefixes, whichever split count the
    launcher picks, against the dense FP32 reference."""
    seq_lens = [seq_len - 37 * i for i in range(requests)]
    q_lens = [8] * requests
    q, cu_q, k_cache, v_cache, page_table, lens = _make(
        seq_lens, q_lens, 32, 4, 64, torch.bfloat16, seed=requests + seq_len
    )
    out = launch_gluon_mha_extend_paged_gfx1250(
        q, cu_q, k_cache, v_cache, page_table, lens, 8, seq_len, window_left, None
    )
    expected = _reference(
        q, k_cache, v_cache, page_table, seq_lens, q_lens, window_left
    )
    torch.testing.assert_close(out.float(), expected, atol=1e-2, rtol=1e-2)


def test_repeated_calls_are_bitwise_identical():
    q, cu_q, k_cache, v_cache, page_table, lens = _make(
        [20000, 3000, 900], [40, 900, 900], 32, 4, 64, torch.bfloat16, seed=9
    )
    args = (q, cu_q, k_cache, v_cache, page_table, lens, 900, 20000, -1, None)
    first = launch_gluon_mha_extend_paged_gfx1250(*args)
    for _ in range(10):
        assert torch.equal(first, launch_gluon_mha_extend_paged_gfx1250(*args))


def test_lengths_and_batches_do_not_recompile(monkeypatch):
    def run(seq_lens, q_lens, width, window_left, seed):
        q, cu_q, k, v, table, lens = _make(
            seq_lens, q_lens, 32, 4, 64, torch.bfloat16, seed=seed
        )
        wide = torch.zeros((len(seq_lens), width), dtype=torch.int32, device="cuda")
        wide[:, : table.shape[1]] = table[:, :width]
        launch_gluon_mha_extend_paged_gfx1250(
            q, cu_q, k, v, wide, lens, max(q_lens), max(seq_lens), window_left, None
        )

    # Warm the split and the single-pass variants of both layer types.
    for window_left in (-1, 2047):
        run([5000], [16], 80, window_left, 1)
        run([5000] * 8, [1000] * 8, 80, window_left, 2)
    with assert_no_triton_compile(
        paged_extend.gluon_mha_extend_paged_gfx1250,
        paged_decode.gluon_mha_decode_paged_reduce_gfx1250,
    ):
        for window_left in (-1, 2047):
            run([7001, 33], [17, 33], 120, window_left, 3)
            run([3000] * 7, [999] * 7, 50, window_left, 4)
            run([300], [5], 9, window_left, 5)


@pytest.mark.parametrize("window_left", [-1, 2047])
def test_warmup_beside_a_fresh_prompt_covers_long_prefixes(window_left):
    """Startup extends have no cached prefix; warming beside one leaves
    nothing to compile for split, narrow or wide batches of the same heads."""
    fresh = _make([600], [600], 32, 4, 64, torch.float8_e4m3fn, seed=11)
    q, cu_q, k, v, table, lens = fresh
    paged_extend.warm_gluon_mha_extend_paged_gfx1250(
        q, cu_q, k, v, table, lens, 600, window_left, None
    )
    launch_gluon_mha_extend_paged_gfx1250(
        q, cu_q, k, v, table, lens, 600, 600, window_left, None
    )
    with assert_no_triton_compile(
        paged_extend.gluon_mha_extend_paged_gfx1250,
        paged_decode.gluon_mha_decode_paged_reduce_gfx1250,
    ):
        for seq_lens, q_lens in (([9000], [37]), ([40000], [4096]), ([300], [5])):
            q, cu_q, k, v, table, lens = _make(
                seq_lens, q_lens, 32, 4, 64, torch.float8_e4m3fn, seed=12
            )
            launch_gluon_mha_extend_paged_gfx1250(
                q,
                cu_q,
                k,
                v,
                table,
                lens,
                max(q_lens),
                max(seq_lens),
                window_left,
                None,
            )


def test_warmup_covers_every_split_count():
    """One 8-row verify request splits its keys up to 128 ways, a split count
    for each reduce width and divisibility; warming beside a fresh prompt
    leaves none to compile."""
    fresh = _make([600], [600], 32, 4, 64, torch.float8_e4m3fn, seed=11)
    paged_extend.warm_gluon_mha_extend_paged_gfx1250(*fresh, 600, -1, None)
    launch_gluon_mha_extend_paged_gfx1250(*fresh, 600, 600, -1, None)
    splits = []
    with assert_no_triton_compile(
        paged_extend.gluon_mha_extend_paged_gfx1250,
        paged_decode.gluon_mha_decode_paged_reduce_gfx1250,
    ):
        # 8k pages see ceil(8k / 8) = k splits of 8 pages.
        for k in (16, 17, 32, 33, 64, 65, 128):
            seq_len = PAGE * (8 * k - 1)
            q, cu_q, k_cache, v_cache, table, lens = _make(
                [seq_len], [8], 32, 4, 64, torch.float8_e4m3fn, seed=k
            )
            launch_gluon_mha_extend_paged_gfx1250(
                q, cu_q, k_cache, v_cache, table, lens, 8, seq_len, -1, None
            )
            splits.append(paged_extend.select_extend_splits(4, 8 * k, 256, 8 * 32))
    assert splits == [16, 17, 32, 33, 64, 65, 128]


@pytest.mark.parametrize("window_left", [-1, 2047])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_extend_api_selects_paged_extend(window_left, dtype):
    """Muse Spark's extend calls, through the public API."""
    seq_lens, q_lens = [4000, 900], [600, 900]
    q, cu_q, k_cache, v_cache, page_table, lens = _make(
        seq_lens, q_lens, 32, 4, 64, dtype, seed=11
    )
    cu_kv = torch.tensor([0, 4000, 4900], dtype=torch.int32, device="cuda")
    kwargs = dict(
        q=q,
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=lens,
        max_seqlen_q=900,
        max_seqlen_k=4000,
        is_causal=True,
        window_left=window_left,
    )
    out = mha_extend_with_kvcache(**kwargs)
    direct = launch_gluon_mha_extend_paged_gfx1250(
        q, cu_q, k_cache, v_cache, page_table, lens, 900, 4000, window_left, None
    )
    assert torch.equal(out, direct)


def test_unsupported_arguments_are_rejected():
    q, cu_q, k_cache, v_cache, page_table, lens = _make(
        [300], [64], 32, 4, 64, torch.bfloat16, seed=1
    )
    with pytest.raises(TypeError, match="share a dtype"):
        launch_gluon_mha_extend_paged_gfx1250(
            q.float(), cu_q, k_cache, v_cache, page_table, lens, 64, 300, -1, None
        )
    with pytest.raises(ValueError, match="requests \\+ 1"):
        launch_gluon_mha_extend_paged_gfx1250(
            q, cu_q[:1], k_cache, v_cache, page_table, lens, 64, 300, -1, None
        )


@pytest.mark.parametrize(
    "dtype,head_dim,seq_len",
    [
        # Just past the K and V bytes at which 16-tile work-groups take over.
        (torch.float8_e4m3fn, 64, 393300),
        (torch.bfloat16, 64, 196700),
        (torch.bfloat16, 128, 98400),
    ],
)
def test_long_prefix_takes_wide_work_groups(dtype, head_dim, seq_len):
    """A chunk on a long cached prefix runs 256 folded rows per work-group;
    a ragged second block and the key splits still match the reference."""
    q_lens = [40, 3]
    seq_lens = [seq_len, 500]
    rows = q_lens[0] * 8
    assert rows >= 16 * paged_extend.WIDE_ROW_TILES and rows % 256
    seen_bytes = (
        2 * seq_len * 4 * head_dim * torch.empty((), dtype=dtype).element_size()
    )
    assert seen_bytes >= paged_extend._WIDE_MIN_KV_BYTES
    q, cu_q, k_cache, v_cache, page_table, lens = _make(
        seq_lens, q_lens, 32, 4, head_dim, dtype, seed=5
    )
    out = launch_gluon_mha_extend_paged_gfx1250(
        q, cu_q, k_cache, v_cache, page_table, lens, 40, seq_len, -1, None
    )
    expected = _reference(q, k_cache, v_cache, page_table, seq_lens, q_lens, -1)
    tol = 6e-2 if dtype == torch.float8_e4m3fn else 1e-2
    torch.testing.assert_close(out.float(), expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("window_left", [-1, 100])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "row_tiles", [paged_extend.ROW_TILES, paged_extend.WIDE_ROW_TILES]
)
@pytest.mark.parametrize("num_splits", [1, 3])
def test_two_row_tiles_a_wave_match_one_bitwise(
    window_left, dtype, row_tiles, num_splits
):
    """A work-group's rows give the same bits whether each wave holds one
    16-row tile or two: only which wave computes a row changes."""
    q_lens = [300, 37, 1]
    seq_lens = [3300, 9000, 65]
    q, cu_q, k_cache, v_cache, page_table, lens = _make(
        seq_lens, q_lens, 32, 4, 64, dtype, seed=11
    )

    def run(wave_row_tiles):
        return paged_extend._run_extend(
            q, cu_q, k_cache, v_cache, page_table, lens, 300, window_left, None,
            row_tiles=row_tiles, wave_row_tiles=wave_row_tiles,
            num_splits=num_splits,
            launch=lambda kernel, grid, *args, **kwargs: kernel[grid](*args, **kwargs),
        )  # fmt: skip

    one, two = run(1), run(2)
    assert torch.equal(one, two)
    expected = _reference(
        q, k_cache, v_cache, page_table, seq_lens, q_lens, window_left
    )
    tol = 6e-2 if dtype == torch.float8_e4m3fn else 1e-2
    torch.testing.assert_close(two.float(), expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("window_left", [-1, 100])
@pytest.mark.parametrize("num_splits", [1, 3])
def test_batched_requests_match_each_request_alone_bitwise(window_left, num_splits):
    """Each request of a ragged batch gets the bits it gets launched alone,
    whatever its place in the grid."""
    seq_lens = [3300, 9000, 65, 700]
    q_lens = [300, 8, 1, 120]
    batch = _make(seq_lens, q_lens, 32, 4, 64, torch.float8_e4m3fn, seed=13)
    q, cu_q, k_cache, v_cache, page_table, lens = batch

    def run(q, cu_q, page_table, lens):
        return paged_extend._run_extend(
            q, cu_q, k_cache, v_cache, page_table, lens, 300, window_left, None,
            row_tiles=paged_extend.ROW_TILES, wave_row_tiles=1,
            num_splits=num_splits,
            launch=lambda kernel, grid, *args, **kwargs: kernel[grid](*args, **kwargs),
        )  # fmt: skip

    together = run(q, cu_q, page_table, lens)
    for request, q_len in enumerate(q_lens):
        begin = int(cu_q[request])
        alone = run(
            q[begin : begin + q_len],
            torch.tensor([0, q_len], dtype=torch.int32, device="cuda"),
            page_table[request : request + 1],
            lens[request : request + 1],
        )
        assert torch.equal(together[begin : begin + q_len], alone)


@pytest.mark.parametrize("window_left", [-1, 2047])
def test_rows_filling_the_cus_match_64_row_work_groups_bitwise(window_left):
    """A batch big enough for 128-row work-groups gives the bits 64-row ones
    give, and matches the reference."""
    cu_count = torch.cuda.get_device_properties(0).multi_processor_count
    # Four 128-row work-groups a CU for each of 4 KV heads, 8 folded heads a row.
    rows = 16 * cu_count + 40
    q_lens = [rows - 100, 100]
    seq_lens = [rows - 100 + 3000, 2100]
    q, cu_q, k_cache, v_cache, page_table, lens = _make(
        seq_lens, q_lens, 32, 4, 64, torch.float8_e4m3fn, seed=17
    )
    out = launch_gluon_mha_extend_paged_gfx1250(
        q, cu_q, k_cache, v_cache, page_table, lens, q_lens[0], seq_lens[0],
        window_left, None,
    )  # fmt: skip
    narrow = paged_extend._run_extend(
        q, cu_q, k_cache, v_cache, page_table, lens, q_lens[0], window_left, None,
        row_tiles=paged_extend.ROW_TILES, wave_row_tiles=1, num_splits=1,
        launch=lambda kernel, grid, *args, **kwargs: kernel[grid](*args, **kwargs),
    )  # fmt: skip
    assert torch.equal(out, narrow)
    expected = _reference(
        q[-100:], k_cache, v_cache, page_table[1:], seq_lens[1:], q_lens[1:],
        window_left,
    )  # fmt: skip
    torch.testing.assert_close(out[-100:].float(), expected, atol=6e-2, rtol=6e-2)
