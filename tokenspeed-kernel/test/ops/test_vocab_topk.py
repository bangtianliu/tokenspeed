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

"""Vocab-parallel top-k: the shard selection and the post-gather merge."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.sampling import (
    torch_vocab_shard_topk,
    torch_vocab_topk_merge,
)
from tokenspeed_kernel.ops.sampling import vocab_shard_topk, vocab_topk_merge
from tokenspeed_kernel.ops.sampling.triton.vocab_topk import (
    _vocab_shard_topk_kernel,
    _vocab_topk_merge_kernel,
    merge_group_chunks,
)
from utils import assert_no_triton_compile

# One TP8 shard of a 202048-token vocabulary, and rank 3's first id.
_SHARD = 25256
_VOCAB_START = 3 * _SHARD


def _logits(
    rows: int,
    seed: int,
    device: str,
    levels: int | None,
    columns: int,
    dtype=torch.bfloat16,
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, columns, generator=gen) * 4
    if levels is not None:
        # Few distinct values: the k-th largest is tied across many columns.
        logits = torch.round(logits * levels / 4) / levels
    return logits.to(device, dtype)


@pytest.mark.parametrize("k", [16, 10])
@pytest.mark.parametrize("levels", [None, 2])
@pytest.mark.parametrize("scale", [None, 0.1767766952966369])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_shard_topk_keeps_the_best_values_lowest_column_first(
    levels, scale, k, dtype, device: str
) -> None:
    """The shard's chunks select in parallel and merge; ties straddling the
    k-th slot (few distinct values) keep the lowest columns."""
    rows = 14
    logits = _logits(rows, 7, device, levels, _SHARD, dtype)
    out = torch.full((rows, 2 * k), -1.0, device=device)

    vocab_shard_topk(
        logits,
        k,
        scale,
        _VOCAB_START,
        out,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
        nan_policy="largest",
    )

    expected = torch.empty_like(out)
    torch_vocab_shard_topk(
        logits,
        k,
        scale,
        _VOCAB_START,
        expected,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
        nan_policy="largest",
    )
    assert torch.equal(out, expected)


@pytest.mark.parametrize("k", [128, 64])
@pytest.mark.parametrize("levels", [None, 2])
def test_shard_topk_splits_a_shard_wider_than_one_program(
    levels, k, device: str
) -> None:
    """A TP4 shard of the same vocabulary has more columns than one program's
    15-bit column key holds; its chunks key only their own columns."""
    rows, columns = 5, 2 * _SHARD
    logits = _logits(rows, 11, device, levels, columns)
    out = torch.full((rows, 2 * k), -1.0, device=device)

    vocab_shard_topk(
        logits,
        k,
        None,
        columns,
        out,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
        nan_policy="largest",
    )

    expected = torch.empty_like(out)
    torch_vocab_shard_topk(
        logits,
        k,
        None,
        columns,
        expected,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
        nan_policy="largest",
    )
    assert torch.equal(out, expected)


def test_merge_groups_chunks_only_past_one_merge() -> None:
    # A TP4 shard (25 chunks): top-128 merges groups of 5 chunks first, top-64
    # (1600 candidates) in one level; a prime chunk count has no groups.
    assert merge_group_chunks(25, 128) == 5
    assert merge_group_chunks(25, 64) == 25
    assert merge_group_chunks(23, 128) == 23
    assert merge_group_chunks(1, 128) == 1


def test_shard_topk_handles_a_shard_narrower_than_its_block(device: str) -> None:
    # 1000 columns pad to a 1024-wide block; the padding never wins.
    logits = -torch.rand(3, 1000, device=device).to(torch.bfloat16) - 1
    out = torch.empty(3, 8, device=device)
    vocab_shard_topk(
        logits,
        4,
        None,
        0,
        out,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
        nan_policy="largest",
    )
    expected = torch.empty_like(out)
    torch_vocab_shard_topk(
        logits,
        4,
        None,
        0,
        expected,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
        nan_policy="largest",
    )
    assert torch.equal(out, expected)


@pytest.mark.parametrize("k", [16, 10])
@pytest.mark.parametrize("ranks", [1, 8])
@pytest.mark.parametrize("softcap", [None, 20.0])
def test_merge_sorts_every_rank_candidates_lowest_slot_first(
    ranks, softcap, k, device: str
) -> None:
    rows = 7
    gen = torch.Generator().manual_seed(ranks)
    # Rows of rank blocks side by side, as a column all-gather lands them;
    # bf16-rounded values tie across ranks.
    values = (torch.randn(rows, ranks, k, generator=gen) * 2).bfloat16().float()
    ids = torch.randint(0, 202048, (rows, ranks, k), generator=gen).float()
    gathered = torch.cat((values, ids), dim=-1).reshape(rows, ranks * 2 * k)
    gathered = gathered.to(device)
    pairs = gathered.view(rows, ranks, 2 * k).transpose(0, 1)
    ids_out = torch.empty(rows, k, dtype=torch.int64, device=device)
    values_out = torch.empty(rows, k, device=device)

    vocab_topk_merge(pairs, k, softcap, ids_out, values_out, nan_policy="largest")

    expected_ids = torch.empty_like(ids_out)
    expected_values = torch.empty_like(values_out)
    torch_vocab_topk_merge(
        pairs, k, softcap, expected_ids, expected_values, nan_policy="largest"
    )
    assert torch.equal(ids_out, expected_ids)
    if softcap is None:
        assert torch.equal(values_out, expected_values)
    else:
        # Triton's softcap goes through sigmoid, torch's through tanh: a few
        # fp32 steps apart.
        torch.testing.assert_close(values_out, expected_values, rtol=1e-5, atol=1e-5)


def test_row_counts_and_shard_offsets_never_recompile(device: str) -> None:
    k = 16
    logits = _logits(24, 1, device, None, _SHARD)
    out = torch.empty(24, 2 * k, device=device)
    pairs = torch.randn(8, 24, 2 * k, device=device)
    ids_out = torch.empty(24, k, dtype=torch.int64, device=device)
    values_out = torch.empty(24, k, device=device)
    # Warm both integer classes of every runtime scalar.
    for rows, start in ((16, 0), (7, 3 * _SHARD)):
        vocab_shard_topk(
            logits[:rows],
            k,
            0.5,
            start,
            out[:rows],
            softcap=20.0,
            softcap_form="sigmoid",
            vocab_mask=None,
            values_out=None,
            halo_out=None,
            nan_policy="largest",
        )
        vocab_topk_merge(
            pairs[:, :rows],
            k,
            20.0,
            ids_out[:rows],
            values_out[:rows],
            nan_policy="largest",
        )
    with assert_no_triton_compile(_vocab_shard_topk_kernel, _vocab_topk_merge_kernel):
        for rows, start in ((1, 7 * _SHARD), (14, _SHARD), (24, 0)):
            vocab_shard_topk(
                logits[:rows],
                k,
                0.1767766952966369,
                start,
                out[:rows],
                softcap=30.0,
                softcap_form="sigmoid",
                vocab_mask=None,
                values_out=None,
                halo_out=None,
                nan_policy="largest",
            )
            vocab_topk_merge(
                pairs[:, :rows],
                k,
                30.0,
                ids_out[:rows],
                values_out[:rows],
                nan_policy="largest",
            )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("ranks", [4, 8])
def test_ignore_nan_top1_is_the_whole_row_argmax(ranks, dtype, device: str) -> None:
    """With ``nan_policy="ignore"`` the merged top-1 of every rank's shard is
    the whole row's ``argmax``: NaN never beats a number (``-inf``
    included), the lowest id wins among equal maxima, and an all-NaN row
    yields -1. ``"largest"`` keeps NaN first, as ``torch.topk``."""
    from tokenspeed_kernel.ops.sampling import argmax

    rows = 8
    shard = _SHARD
    logits = _logits(rows, 13, device, 2, ranks * shard, dtype)
    # Row 0: scattered NaN. Row 1: rank 0's whole shard NaN. Row 2: all NaN.
    # Row 3: all -inf but one NaN. Row 4: the maximum repeated across ranks.
    logits[0, [5, shard + 7, (ranks - 1) * shard]] = float("nan")
    logits[1, :shard] = float("nan")
    logits[2] = float("nan")
    logits[3] = float("-inf")
    logits[3, shard + 3] = float("nan")
    logits[4, [(ranks - 1) * shard + 2, shard + 9, 2 * shard]] = 100.0
    expected = argmax(logits)
    assert expected[2].item() == -1 and expected[4].item() == shard + 9
    for policy in ("ignore", "largest"):
        pairs = torch.empty(ranks, rows, 2, dtype=torch.float32, device=device)
        for rank in range(ranks):
            vocab_shard_topk(
                logits[:, rank * shard : (rank + 1) * shard],
                1,
                None,
                rank * shard,
                pairs[rank],
                softcap=None,
                softcap_form=None,
                vocab_mask=None,
                values_out=None,
                halo_out=None,
                nan_policy=policy,
            )
        ids = torch.empty(rows, 1, dtype=torch.int64, device=device)
        values = torch.empty(rows, 1, dtype=torch.float32, device=device)
        vocab_topk_merge(pairs, 1, None, ids, values, nan_policy=policy)
        ref_ids = torch.empty_like(ids)
        ref_values = torch.empty_like(values)
        ref_pairs = torch.empty_like(pairs)
        for rank in range(ranks):
            torch_vocab_shard_topk(
                logits[:, rank * shard : (rank + 1) * shard],
                1,
                None,
                rank * shard,
                ref_pairs[rank],
                softcap=None,
                softcap_form=None,
                vocab_mask=None,
                values_out=None,
                halo_out=None,
                nan_policy=policy,
            )
        torch_vocab_topk_merge(ref_pairs, 1, None, ref_ids, ref_values, policy)
        assert torch.equal(ids, ref_ids), policy
        same = (values == ref_values) | (values.isnan() & ref_values.isnan())
        assert bool(same.all()), policy
        if policy == "ignore":
            assert torch.equal(ids[:, 0], expected)
        else:
            # NaN first: rows 0-3 keep a NaN at its lowest id.
            assert ids[:4, 0].tolist() == [5, 0, 0, shard + 3]
