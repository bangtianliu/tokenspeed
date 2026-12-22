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

"""The greedy sampler on vocab-sharded logits equals it on gathered rows.

Each of eight simulated ranks hands the sampler its raw LM-head shard; the
sampler takes each row's argmax per shard (logit scale, softcap and grammar
mask fused) and gathers one (value, id) pair per rank. Tokens, accepted
windows and accept lengths must be bitwise those of the same backend on the
whole rows the logits processor produces (gather, scale + softcap, then the
in-place mask), including rows whose maximum repeats across shards, rows the
mask disallows wholly, and NaN logits.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed_kernel.ops.sampling import vocab_shard_topk  # noqa: E402
from tokenspeed_kernel.ops.sampling.triton.vocab_topk import (  # noqa: E402
    _vocab_shard_topk_kernel,
    _vocab_topk_merge_kernel,
)

from tokenspeed.runtime.grammar.base_grammar_backend import (  # noqa: E402
    get_apply_vocab_mask_func,
)
from tokenspeed.runtime.layers import sampled_vocab_shard as shard_module  # noqa: E402
from tokenspeed.runtime.layers.logits_processor import (  # noqa: E402
    LogitsProcessorOutput,
    fused_softcap_generic,
)
from tokenspeed.runtime.layers.sampled_vocab_shard import (  # noqa: E402
    SampledVocabShard,
)
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.greedy import (  # noqa: E402
    GreedySamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_batch_info import (  # noqa: E402
    SamplingBatchInfo,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)

RANKS = 8
SHARD = 2600
VOCAB = RANKS * SHARD
SCALE = 0.17677669529663687
SOFTCAP = 20.0
BS = 3
N = 8
POOL = 8


def _config(**overrides) -> SamplingBackendConfig:
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        enable_speculative_sampling=False,
        sampling_stream="batch",
        logprob_order="torch",
        max_bs=BS,
        max_draft_tokens_per_req=N,
        max_req_pool_size=POOL,
        vocab_size=VOCAB,
        device="cuda",
        tp_group=tuple(range(RANKS)),
        # One process stands in for the group: nothing to broadcast.
        enable_tp_sync=False,
    )
    return dataclasses.replace(config, **overrides)


def _info(mask: torch.Tensor | None) -> SamplingBatchInfo:
    return SamplingBatchInfo(
        req_pool_indices=torch.tensor([2, 5, 7], dtype=torch.int64, device="cuda"),
        valid_cache_lengths=torch.arange(
            1000, 1000 + POOL + 1, dtype=torch.int32, device="cuda"
        ),
        vocab_mask=mask,
        apply_vocab_mask=get_apply_vocab_mask_func("xgrammar"),
        vocab_size=VOCAB,
        device="cuda",
    )


def _pack_mask(allowed: torch.Tensor) -> torch.Tensor:
    """xgrammar's int32 bitmask of a ``[rows, VOCAB]`` bool tensor."""
    rows = allowed.shape[0]
    bits = allowed.view(rows, -1, 32).to(torch.int64) << torch.arange(32)
    bits = bits.sum(-1)
    return torch.where(bits >= 2**31, bits - 2**32, bits).to("cuda", torch.int32)


class _Group:
    """Eight ranks' raw shards of random logits, with the hard rows planted.

    Row 0 repeats its maximum in shards 6, 1 and 3 (lowest id in shard 1);
    row 1 repeats it twice inside shard 4; with ``masked``, row 2 allows no
    token at all; with ``nan``, rows 3 and 4 carry NaN logits, row 4 in
    every column of shard 0.
    """

    def __init__(self, rows: int, seed: int, masked: bool, nan: bool):
        gen = torch.Generator().manual_seed(seed)
        raw = torch.randn(rows, VOCAB, generator=gen) * 3
        # One dominant token per row, so drafts of it are mostly accepted.
        peaks = torch.randint(0, VOCAB, (rows,), generator=gen)
        raw[torch.arange(rows), peaks] += 80
        raw[0, [6 * SHARD + 5, 1 * SHARD + 900, 3 * SHARD + 17]] = 200.0
        raw[1, [4 * SHARD + 1500, 4 * SHARD + 40]] = 200.0
        if nan:
            raw[3, [SHARD + 3, 7 * SHARD + 2]] = float("nan")
            raw[4, :SHARD] = float("nan")
        self.raw = raw.to("cuda", torch.bfloat16)
        self.mask = None
        allowed = torch.ones(rows, VOCAB, dtype=torch.bool)
        if masked:
            allowed = torch.rand(rows, VOCAB, generator=gen) < 0.5
            allowed[torch.arange(rows), peaks] = True
            allowed[0, [6 * SHARD + 5, 1 * SHARD + 900, 3 * SHARD + 17]] = True
            allowed[1, [4 * SHARD + 1500, 4 * SHARD + 40]] = True
            allowed[2] = False
            self.mask = _pack_mask(allowed)
        # The logits processor's whole rows: gathered, then scaled and capped.
        self.whole = self.raw.clone()
        fused_softcap_generic(self.whole, SOFTCAP, SCALE)

    def shard(self, rank: int) -> SampledVocabShard:
        return SampledVocabShard(
            logits=self.raw[:, rank * SHARD : (rank + 1) * SHARD],
            columns=SHARD,
            vocab_start=rank * SHARD,
            logit_scale=SCALE,
            softcap=SOFTCAP,
            softcap_form="sigmoid",
            tp_size=RANKS,
            tp_group=tuple(range(RANKS)),
            gather_full=lambda logits: self.whole.clone(),
        )

    def all_gather_single(self, landing, staged, group):
        """Every rank's packed pair, rank-major, as the group would send."""
        rows, width = staged.shape
        for peer in range(RANKS):
            vocab_shard_topk(
                self.raw[:rows, peer * SHARD : (peer + 1) * SHARD],
                width // 2,
                SCALE,
                peer * SHARD,
                landing[peer * rows : (peer + 1) * rows],
                softcap=SOFTCAP,
                softcap_form="sigmoid",
                vocab_mask=None if self.mask is None else self.mask[:rows],
                values_out=None,
                halo_out=None,
                nan_policy="ignore",
            )


def _outputs(group: _Group, rank: int):
    """The whole-row output, then rank ``rank``'s shard output."""
    return (
        LogitsProcessorOutput(next_token_logits=group.whole.clone()),
        LogitsProcessorOutput(next_token_logits=None, vocab_shard=group.shard(rank)),
    )


@requires_cuda
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("nan", [False, True])
def test_sample_on_shards_matches_whole_rows(monkeypatch, masked, nan) -> None:
    rows = 5
    group = _Group(rows, 21, masked, nan)
    monkeypatch.setattr(shard_module, "all_gather_single", group.all_gather_single)
    results = []
    for logits_output in _outputs(group, 2):
        backend = GreedySamplingBackend(_config(max_bs=rows))
        sampled, _ = backend.sample(logits_output, _info(group.mask))
        results.append(sampled.clone())
    assert torch.equal(results[1], results[0])
    # The repeated maximum resolves to its lowest id.
    assert results[0][:2].tolist() == [SHARD + 900, 4 * SHARD + 40]


@requires_cuda
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("nan", [False, True])
def test_verify_on_shards_matches_whole_rows(monkeypatch, masked, nan) -> None:
    rows = BS * N
    group = _Group(rows, 11, masked, nan)
    monkeypatch.setattr(shard_module, "all_gather_single", group.all_gather_single)
    # Draft each row's whole-row argmax, then break request 1's window midway
    # and request 2's at once, so windows are accepted fully and partly.
    drafts = torch.nan_to_num(group.whole.float(), nan=-1e30).argmax(-1)
    candidates = torch.zeros(BS, N, dtype=torch.int32, device="cuda")
    candidates[:, 1:] = drafts.view(BS, N)[:, :-1].to(torch.int32)
    candidates[1, 4] = (candidates[1, 4] + 1) % VOCAB
    candidates[2, 1] = (candidates[2, 1] + 1) % VOCAB
    results = []
    for logits_output in _outputs(group, 5):
        backend = GreedySamplingBackend(_config())
        predict, accept_length = backend.verify(
            logits_output, _info(group.mask), candidates, tree=None
        )
        results.append((predict.clone(), accept_length.clone()))
    assert torch.equal(results[1][0], results[0][0])
    assert torch.equal(results[1][1], results[0][1])
    lengths = results[0][1].tolist()
    assert min(lengths) < N and max(lengths) > 1


@requires_cuda
def test_shard_argmax_only_where_the_sampler_reads_only_argmax() -> None:
    assert GreedySamplingBackend(_config()).vocab_shard_top_k() == 1
    # Whole-row readers keep the gathered rows.
    for overrides in (
        {"tp_group": None},
        {"enable_output_logprobs": True},
        {"enable_output_cumulative_probs": True},
        {"enable_nan_detection": True},
    ):
        backend = GreedySamplingBackend(_config(**overrides))
        assert backend.vocab_shard_top_k() is None, overrides


def _kernel_test_utils():
    helper = Path(__file__).resolve().parents[3] / "tokenspeed-kernel/test/utils.py"
    spec = importlib.util.spec_from_file_location("kernel_test_utils", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@requires_cuda
def test_warmup_compiles_what_serving_runs(monkeypatch) -> None:
    """After the startup warmup, sample and verify on shards compile nothing,
    with or without a grammar mask, at batch sizes the warmup did not run.

    The head (four ranks, no scale or softcap, its own shard width) differs
    from every other test's head, so only this test compiles its kernels.
    """
    ranks = 4
    shard = 1700
    vocab = ranks * shard
    raw = (
        torch.randn(BS * N, vocab, generator=torch.Generator().manual_seed(41)) * 3
    ).to("cuda", torch.bfloat16)

    def shard_of(rows: int) -> SampledVocabShard:
        return SampledVocabShard(
            logits=raw[:rows, shard : 2 * shard],
            columns=shard,
            vocab_start=shard,
            logit_scale=None,
            softcap=None,
            softcap_form=None,
            tp_size=ranks,
            tp_group=tuple(range(ranks)),
            gather_full=lambda logits: raw[:rows].clone(),
        )

    def all_gather_single(landing, staged, group):
        rows, width = staged.shape
        for peer in range(ranks):
            vocab_shard_topk(
                raw[:rows, peer * shard : (peer + 1) * shard],
                width // 2,
                None,
                peer * shard,
                landing[peer * rows : (peer + 1) * rows],
                softcap=None,
                softcap_form=None,
                vocab_mask=None,
                values_out=None,
                halo_out=None,
                nan_policy="ignore",
            )

    monkeypatch.setattr(shard_module, "all_gather_single", all_gather_single)
    backend = GreedySamplingBackend(
        _config(vocab_size=vocab, tp_group=tuple(range(ranks)))
    )
    backend.warmup_vocab_shard_sampling(
        shard_of(N),
        torch.zeros((1, N), dtype=torch.int32, device="cuda"),
        draft_q=None,
        with_vocab_mask=True,
        draft_probs=None,
    )
    mask = torch.full(
        (BS * N, (vocab + 31) // 32), -1, dtype=torch.int32, device="cuda"
    )
    kernels = (_vocab_shard_topk_kernel, _vocab_topk_merge_kernel)
    with _kernel_test_utils().assert_no_triton_compile(*kernels):
        for masked in (False, True):
            info = _info(mask[:BS] if masked else None)
            info.vocab_size = vocab
            sampled, _ = backend.sample(
                LogitsProcessorOutput(next_token_logits=None, vocab_shard=shard_of(BS)),
                info,
            )
            assert bool(((sampled >= 0) & (sampled < vocab)).all())
            info = _info(mask if masked else None)
            info.vocab_size = vocab
            _, accept_length = backend.verify(
                LogitsProcessorOutput(
                    next_token_logits=None, vocab_shard=shard_of(BS * N)
                ),
                info,
                torch.zeros((BS, N), dtype=torch.int32, device="cuda"),
                tree=None,
            )
            assert bool(((accept_length >= 1) & (accept_length <= N)).all())
