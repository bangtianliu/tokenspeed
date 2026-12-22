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

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.sampling import argmax as sampling_argmax
from tokenspeed_kernel.ops.sampling import (
    write_synthetic_verify_outputs,
)
from tokenspeed_kernel.ops.sampling.cuda import (
    verify_chain_greedy as _verify_chain_greedy_cuda,
)
from tokenspeed_kernel.ops.sampling.triton import (
    verify_chain_target_sampled,
    verify_chain_target_sampled_synthetic,
    verify_tree,
)
from tokenspeed_kernel.registry import error_fn

from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.base import (
    SamplingBackend,
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.tree_verify import (
    accepted_path_rows,
)
from tokenspeed.runtime.sampling.utils import (
    gather_packed_token_logprobs,
    gather_token_logprobs,
)
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
    from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ, TreeVerifyBatch


def _verify_chain_greedy_torch(
    predicts: torch.Tensor,  # [bs * N] int32, in/out
    accept_index: torch.Tensor,  # [bs, N] int32, out
    accept_token_num: torch.Tensor,  # [bs] int32, out
    candidates: torch.Tensor,  # [bs, N] int32
    target_predict: torch.Tensor,  # [bs, N] int64 (argmax output)
    batch_size: int,
    num_draft_tokens: int,
) -> None:
    """Pure-torch equivalent of tokenspeed_kernel.verify_chain_greedy.

    Used on non-CUDA devices; CUDA/ROCm fallbacks share the fused verifier.
    """

    bs = batch_size
    n = num_draft_tokens

    # For i in 1..n-1: candidates[b, i] accepted iff it equals target_predict[b, i-1].
    # Accepted prefix length per row = longest-leading-1s of the match array.
    match = candidates[:, 1:] == target_predict[:, :-1].to(
        candidates.dtype
    )  # [bs, n-1]
    leading = torch.cumprod(match.to(torch.int32), dim=1)  # [bs, n-1]
    num_accepted = leading.sum(dim=1).to(torch.int32)  # [bs]

    # Fill all of `predicts` with target_predict; slots outside the accepted
    # prefix are harmless because accept_index keeps them at -1 and callers
    # mask on that. The CUDA kernel writes only the accepted prefix and the
    # bonus slot, leaving the rest as the caller passed them in.
    predicts.copy_(target_predict.reshape(-1).to(torch.int32))

    device = candidates.device
    pos = torch.arange(n, device=device).unsqueeze(0)  # [1, n]
    batch_off = torch.arange(bs, device=device).unsqueeze(1) * n  # [bs, 1]
    flat_idx = (batch_off + pos).to(torch.int32)  # [bs, n]
    valid = pos <= num_accepted.unsqueeze(1)  # [bs, n]
    accept_index.copy_(torch.where(valid, flat_idx, torch.full_like(accept_index, -1)))
    accept_token_num.copy_(num_accepted)


def _verify_chain_greedy(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    batch_size: int,
    num_draft_tokens: int,
    *,
    include_bonus: bool,
) -> None:
    # Prefer the CUDA kernel when available AND the tensors are on CUDA.
    if _verify_chain_greedy_cuda is not error_fn and candidates.is_cuda:
        # The CUDA kernel writes only accepted indices; other implementations
        # write their complete output window, including the rejected suffix.
        accept_index.fill_(-1)
        _verify_chain_greedy_cuda(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates,
            target_predict=target_predict,
            batch_size=batch_size,
            num_draft_tokens=num_draft_tokens,
        )
        if include_bonus:
            accept_token_num += 1
        return

    if candidates.is_cuda:
        if (
            candidates.shape != (batch_size, num_draft_tokens)
            or target_predict.shape != candidates.shape
        ):
            raise ValueError(
                f"Greedy verification expects candidates and target_predict shapes "
                f"{(batch_size, num_draft_tokens)}, got candidates "
                f"{tuple(candidates.shape)} and target_predict {tuple(target_predict.shape)}"
            )
        verify_chain_target_sampled(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates,
            target_sampled=target_predict,
            write_rejected_targets=True,
            include_bonus=include_bonus,
        )
        return

    _verify_chain_greedy_torch(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        target_predict=target_predict,
        batch_size=batch_size,
        num_draft_tokens=num_draft_tokens,
    )
    if include_bonus:
        accept_token_num += 1


def _verify_chain_greedy_synthetic(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    batch_size: int,
    num_draft_tokens: int,
    synthetic_lengths: torch.Tensor,
    *,
    include_bonus: bool,
) -> None:
    """Synthetic-acceptance greedy chain verify (separate benchmark entry)."""
    if _verify_chain_greedy_cuda is error_fn and candidates.is_cuda:
        if (
            candidates.shape != (batch_size, num_draft_tokens)
            or target_predict.shape != candidates.shape
        ):
            raise ValueError(
                f"Greedy verification expects candidates and target_predict shapes "
                f"{(batch_size, num_draft_tokens)}, got candidates "
                f"{tuple(candidates.shape)} and target_predict {tuple(target_predict.shape)}"
            )
        verify_chain_target_sampled_synthetic(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates,
            target_sampled=target_predict,
            synthetic_lengths=synthetic_lengths,
            write_rejected_targets=True,
            include_bonus=include_bonus,
        )
        return

    _verify_chain_greedy(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        target_predict=target_predict,
        batch_size=batch_size,
        num_draft_tokens=num_draft_tokens,
        include_bonus=False,
    )
    write_synthetic_verify_outputs(
        candidates,
        target_predict,
        synthetic_lengths,
        predicts,
        accept_index,
        accept_token_num,
    )
    if include_bonus:
        accept_token_num += 1


def verify_packed_chain_greedy(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_length: torch.Tensor,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    """Verify packed target predictions into ordinary fixed-width output buffers.

    ``candidates`` and ``accept_index`` are [requests, proposal_width],
    ``predicts`` is flat storage of the same size, and ``accept_length`` is
    [requests]. ``target_predict`` contains packed argmax IDs (possibly with
    trailing graph padding); ``query_start_loc`` is their [requests + 1] CSR.
    Live intervals contain 1..proposal_width rows; an empty interval is an
    inactive request. Returned lengths include the target bonus token.

    Reuses the ordinary chain verifier. Only the small token-ID matrix is
    expanded, never the logits or target activations. Acceptance is capped at
    the number of computed query rows; a match at the last computed prediction
    is emitted as the bonus and must not advance beyond its input KV row.
    The caller retains ownership of TP output agreement and stop conditions.
    """
    if candidates.ndim != 2:
        raise ValueError("packed greedy candidates must be a matrix")
    bs, width = candidates.shape
    if (
        width < 1
        or target_predict.ndim != 1
        or query_start_loc.shape != (bs + 1,)
        or query_start_loc.dtype not in (torch.int32, torch.int64)
        or predicts.shape != (bs * width,)
        or accept_index.shape != (bs, width)
        or accept_length.shape != (bs,)
    ):
        raise ValueError("packed greedy verification buffers disagree")
    tensors = (predicts, accept_index, accept_length, target_predict, query_start_loc)
    if any(t.device != candidates.device for t in tensors):
        raise ValueError("packed verification tensors must share a device")
    lengths = query_start_loc.diff()
    if not candidates.is_cuda and (
        query_start_loc[0] != 0
        or query_start_loc[-1] > target_predict.numel()
        or (lengths < 0).any()
        or (lengths > width).any()
    ):
        raise ValueError("packed target intervals must fit proposal storage")
    if bs == 0 or target_predict.numel() == 0:
        predicts.zero_()
        accept_index.fill_(-1)
        accept_length.zero_()
        return
    columns = torch.arange(width, device=candidates.device)[None, :]
    rows = query_start_loc[:-1, None].to(torch.int64) + columns
    expanded = target_predict[rows.clamp(0, target_predict.numel() - 1)]
    expanded = torch.where(columns < lengths[:, None], expanded, -1)
    _verify_chain_greedy(
        predicts,
        accept_index,
        accept_length,
        candidates,
        expanded,
        bs,
        width,
        include_bonus=False,
    )
    accept_length.copy_(torch.minimum(accept_length + 1, lengths))
    unused = columns >= accept_length[:, None]
    accept_index.masked_fill_(unused, -1)
    # The fused verifier leaves the rejected suffix of a reused buffer unwritten.
    predicts.view(bs, width).masked_fill_(unused, 0)


class GreedySamplingBackend(SamplingBackend):
    """Greedy-only backend: argmax for single-step, chain-greedy verify for
    multi-step verification. No flashinfer / min_p / penalty machinery, no
    coin buffers. Verify uses the fused CUDA kernel when available; falls
    back to the shared Triton target-token verifier on CUDA/ROCm and a
    pure-torch implementation on other devices.

    sampling_info is ignored for single-step (always argmax). verify() also
    treats every request as greedy — stochastic verification is not
    supported. Intended as the default backend and as a fallback when
    flashinfer is unavailable."""

    _SUPPORTS_SYNTHETIC_ACCEPTANCE = True
    _SUPPORTS_OUTPUT_CUMULATIVE_PROBS = True
    supports_tree_verify = True
    supports_packed_verify = True

    def __init__(self, config: SamplingBackendConfig) -> None:
        super().__init__(config)

        self._ones_buf = torch.ones(
            (config.max_bs,), dtype=torch.int32, device=config.device
        )
        # Pre-allocated int32 buffer for ``sample``'s argmax output: lets the
        # cute_dsl kernel write int32 token ids directly, skipping the
        # ``.to(torch.int32)`` cast and its elementwise launch in the
        # CUDA-graph-captured hot path.
        self._sample_token_buf = torch.empty(
            (config.max_bs,), dtype=torch.int32, device=config.device
        )
        self._init_vocab_shard_buffers(config)

    def _init_vocab_shard_buffers(self, config: SamplingBackendConfig) -> None:
        """Scratch of the argmax over vocabulary shards.

        Under TP, sample and verify read only each row's argmax, so they take
        it per vocabulary shard and gather one (value, id) pair per rank
        (``SampledVocabShard.top_k`` at k=1) instead of the whole rows.
        Output logprobs and cumulative probabilities read whole rows, and NaN
        detection checks them, so the shard argmax is off with any of them.
        """
        tp_size = 1 if config.tp_group is None else len(config.tp_group)
        self._vocab_shard_top_k: int | None = None
        self._vocab_shard_staged: torch.Tensor | None = None
        self._vocab_shard_landing: torch.Tensor | None = None
        self._vocab_shard_values: torch.Tensor | None = None
        # int64, the dtype ``sampling_argmax`` hands verify.
        self._vocab_shard_predict: torch.Tensor | None = None
        # Logprobs and cumulative probabilities read the whole distribution, and
        # NaN detection scans whole rows, so those keep the gathered rows.
        if (
            tp_size <= 1
            or config.enable_output_logprobs
            or config.enable_output_cumulative_probs
            or config.enable_nan_detection
        ):
            return
        rows = max(config.max_bs * config.max_draft_tokens_per_req, config.max_bs, 1)
        self._vocab_shard_top_k = 1
        self._vocab_shard_staged = torch.empty(
            (rows * 2,), dtype=torch.float32, device=config.device
        )
        self._vocab_shard_landing = torch.empty(
            (tp_size * rows * 2,), dtype=torch.float32, device=config.device
        )
        self._vocab_shard_values = torch.empty(
            (rows,), dtype=torch.float32, device=config.device
        )
        self._vocab_shard_predict = torch.empty(
            (rows,), dtype=torch.int64, device=config.device
        )

    def vocab_shard_top_k(self) -> int | None:
        return self._vocab_shard_top_k

    def _vocab_shard_argmax(
        self,
        shard: SampledVocabShard,
        vocab_mask: torch.Tensor | None,
        ids_out: torch.Tensor,
    ) -> None:
        """Each row's argmax over the whole vocabulary into ``ids_out``
        (``[rows]``, int32 or int64), from this rank's vocabulary shard.

        ``vocab_shard_topk`` keeps the lowest column among equal values and
        ``vocab_topk_merge`` the lowest rank, whose shard starts lowest, so
        the id is the lowest among the row's maxima, as ``sampling_argmax``
        picks from the gathered row. NaN is ignored as there too.
        """
        assert self._vocab_shard_staged is not None
        assert self._vocab_shard_landing is not None
        assert self._vocab_shard_values is not None
        rows = shard.logits.shape[0]
        shard.top_k(
            1,
            None if vocab_mask is None else vocab_mask[:rows],
            self._vocab_shard_staged[: rows * 2].view(rows, 2),
            self._vocab_shard_landing[: shard.tp_size * rows * 2].view(
                shard.tp_size * rows, 2
            ),
            ids_out.view(rows, 1),
            self._vocab_shard_values[:rows].view(rows, 1),
            None,
            # As sampling_argmax: NaN never beats a number; an all-NaN row is -1.
            nan_policy="ignore",
        )

    def warmup_vocab_shard_sampling(
        self,
        shard: SampledVocabShard,
        candidates: torch.Tensor,
        *,
        draft_q: DraftTreeQ | None,
        with_vocab_mask: bool,
        draft_probs: torch.Tensor | None,
    ) -> None:
        """Compile ``sample`` and ``verify`` from vocabulary shards before
        serving, with and without a vocabulary mask when the server applies
        one. Greedy verification reads neither draft input."""
        del draft_q, draft_probs
        device = shard.logits.device
        num_tokens_per_req = candidates.shape[1]
        masks: list[torch.Tensor | None] = [None]
        if with_vocab_mask:
            # Every token allowed, in the int32 bitmask layout of the grammar.
            words = (self.config.vocab_size + 31) // 32
            masks.append(
                torch.full(
                    (num_tokens_per_req, words), -1, dtype=torch.int32, device=device
                )
            )
        valid_cache_lengths = torch.zeros(
            (self.config.max_req_pool_size + 1,), dtype=torch.int32, device=device
        )

        def info(mask: torch.Tensor | None, rows: int) -> SamplingBatchInfo:
            return SamplingBatchInfo(
                req_pool_indices=torch.zeros((1,), dtype=torch.int64, device=device),
                valid_cache_lengths=valid_cache_lengths,
                vocab_mask=None if mask is None else mask[:rows],
                vocab_size=self.config.vocab_size,
                device=device,
            )

        for mask in masks:
            self.sample(
                LogitsProcessorOutput(
                    next_token_logits=None, vocab_shard=shard.rows(slice(0, 1))
                ),
                info(mask, 1),
            )
            self.verify(
                LogitsProcessorOutput(next_token_logits=None, vocab_shard=shard),
                info(mask, num_tokens_per_req),
                candidates,
                tree=None,
            )

    def reads_only_argmax(self) -> bool:
        # Logprobs read the full distribution.
        return not self.config.enable_output_logprobs

    @nvtx_range("sampling:sample", color="yellow")
    def sample(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shard = logits_output.vocab_shard
        if shard is not None:
            # Rows stayed vocab-sharded: the shard selection applies the mask
            # and merges the same all-gathered per-shard winners on every rank,
            # so tokens are already bit-identical across TP ranks (mirrors
            # SonicSamplingBackend.sample).
            bs = shard.logits.shape[0]
            tokens = self._sample_token_buf[:bs]
            self._vocab_shard_argmax(shard, sampling_info.vocab_mask, tokens)
            return tokens, self._ones_buf[:bs]
        logits = logits_output.next_token_logits
        # Grammar bitmask apply — captured inside the CUDA graph. Buffer is
        # pre-bound by bind_grammar_mask_buf; non-grammar rows stay all-ones
        # so apply is a no-op.
        if sampling_info.vocab_mask is not None:
            sampling_info.apply_vocab_mask(
                logits=logits, vocab_mask=sampling_info.vocab_mask
            )
        bs = logits.shape[0]
        if logits_output.next_token_ids is not None:
            tokens = self._sample_token_buf[:bs].copy_(logits_output.next_token_ids)
        else:
            tokens = sampling_argmax(logits, out=self._sample_token_buf[:bs])

        # TP-rank sync (rank 0 wins), mirrors FlashInferSamplingBackend.sample.
        # All-gathered logits are not bit-identical across ranks, so per-rank
        # argmax can diverge; an unsynced token id desyncs batch composition and
        # deadlocks a downstream model all-reduce.
        self.maybe_broadcast(tokens)

        if self.config.enable_output_logprobs:
            logits_output.next_token_logprobs = gather_token_logprobs(
                logits, tokens, logprob_order=self.config.logprob_order
            )

        return tokens, self._ones_buf[:bs]

    @nvtx_range("sampling:verify", color="yellow")
    def verify(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        *,
        tree: TreeVerifyBatch | None,
        query_start_loc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if query_start_loc is not None and (
            tree is not None
            or self.config.synthetic_acceptance_length is not None
            or self.config.enable_output_cumulative_probs
        ):
            raise ValueError("packed greedy verification requires plain chain sampling")
        bs = candidates.shape[0]
        num_tokens_per_req = candidates.shape[1]

        predict = self._predict_buf[: bs * num_tokens_per_req]
        accept_index = self._accept_index_buf[: bs * num_tokens_per_req].view(
            bs, num_tokens_per_req
        )
        accept_length = self._accept_length_buf[:bs]

        logits = logits_output.next_token_logits
        shard = logits_output.vocab_shard
        if shard is not None:
            # Rows stayed vocab-sharded: the shard selection applies the
            # per-draft-position mask (already in target-logit order).
            assert self._vocab_shard_predict is not None
            target_predict = self._vocab_shard_predict[: shard.logits.shape[0]]
            self._vocab_shard_argmax(shard, sampling_info.vocab_mask, target_predict)
        else:
            # Per-draft-position grammar bitmask. Full-width masks are
            # request-major; the executor has already gathered packed masks
            # into target-logit order.
            if sampling_info.vocab_mask is not None:
                sampling_info.apply_vocab_mask(
                    logits=logits,
                    vocab_mask=sampling_info.vocab_mask,
                )
            target_predict = (
                logits_output.next_token_ids
                if logits_output.next_token_ids is not None
                else sampling_argmax(logits)
            )
        if query_start_loc is None:
            target_predict = target_predict.reshape(bs, num_tokens_per_req)

        if query_start_loc is not None:
            verify_packed_chain_greedy(
                predict,
                accept_index,
                accept_length,
                candidates.to(torch.int32),
                target_predict,
                query_start_loc,
            )
        elif tree is not None:
            # The accepted path rides in accept_index so the TP broadcast below carries it.
            verify_tree(
                predict,
                accept_length,
                accept_index,
                candidates.to(torch.int32),
                tree.parents,
                target_predict.view(-1),
            )
        else:
            if self.config.enable_output_logprobs and num_tokens_per_req > 1:
                predict.copy_(target_predict.reshape(-1))
            if self.config.synthetic_acceptance_length is not None:
                row_offset = sampling_info.batch_row_offset
                synthetic_lengths = self._synthetic_lengths[
                    row_offset : row_offset + bs
                ]
                _verify_chain_greedy_synthetic(
                    predicts=predict,
                    accept_index=accept_index,
                    accept_token_num=accept_length,
                    candidates=candidates.to(torch.int32),
                    target_predict=target_predict,
                    batch_size=bs,
                    num_draft_tokens=num_tokens_per_req,
                    synthetic_lengths=synthetic_lengths,
                    include_bonus=True,
                )
            else:
                _verify_chain_greedy(
                    predicts=predict,
                    accept_index=accept_index,
                    accept_token_num=accept_length,
                    candidates=candidates.to(torch.int32),
                    target_predict=target_predict,
                    batch_size=bs,
                    num_draft_tokens=num_tokens_per_req,
                    include_bonus=True,
                )

        # TP-rank sync on the full verify-output triple for gathered rows only
        # (mirrors SonicSamplingBackend.verify). Sharded rows merge the same
        # all-gathered per-shard winners on every rank, and candidates /
        # grammar masks / synthetic lengths are rank-identical, so the verify
        # outputs are already bit-identical across TP ranks.
        if shard is None:
            self.broadcast_verify_outputs()

        if self.config.enable_output_logprobs:
            if query_start_loc is not None:
                logits_output.next_token_logprobs = gather_packed_token_logprobs(
                    logits,
                    predict,
                    accept_index,
                    query_start_loc,
                    logprob_order=self.config.logprob_order,
                )
            else:
                if tree is not None:
                    logits = logits.index_select(0, accepted_path_rows(accept_index))
                logits_output.next_token_logprobs = gather_token_logprobs(
                    logits, predict, logprob_order=self.config.logprob_order
                )

        return predict, accept_length

    @nvtx_range("sampling:verify_and_stop", color="yellow")
    def verify_and_stop_from_vocab_shard(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        *,
        req_pool_indices: torch.Tensor,
        valid_cache_lengths: torch.Tensor,
        stop_token_ids: torch.Tensor,
        token_limits: torch.Tensor,
        stopped: torch.Tensor,
        request_ends: torch.Tensor,
        padding_index: int,
        ended_code: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather shard winners and fuse the merge with chain
        verify + decode stop conditions. Caller checks _can_use_fused_verify_stop."""
        from tokenspeed_kernel.ops.sampling import vocab_topk_merge_verify_stop

        shard = logits_output.vocab_shard
        assert shard is not None
        assert self._vocab_shard_staged is not None
        assert self._vocab_shard_landing is not None

        bs, num_tokens_per_req = candidates.shape
        rows = shard.logits.shape[0]
        predict = self._predict_buf[: bs * num_tokens_per_req]
        accept_index = self._accept_index_buf[: bs * num_tokens_per_req].view(
            bs, num_tokens_per_req
        )
        accept_length = self._accept_length_buf[:bs]

        gathered = shard.gather_top1(
            (
                None
                if sampling_info.vocab_mask is None
                else sampling_info.vocab_mask[:rows]
            ),
            self._vocab_shard_staged[: rows * 2].view(rows, 2),
            self._vocab_shard_landing[: shard.tp_size * rows * 2].view(
                shard.tp_size * rows, 2
            ),
        )
        synthetic_lengths = None
        if self.config.synthetic_acceptance_length is not None:
            row_offset = sampling_info.batch_row_offset
            synthetic_lengths = self._synthetic_lengths[row_offset : row_offset + bs]

        vocab_topk_merge_verify_stop(
            pairs=gathered,
            candidates=candidates.to(torch.int32),
            synthetic_lengths=synthetic_lengths,
            predicts=predict,
            accept_index=accept_index,
            accept_lengths=accept_length,
            req_pool_indices=req_pool_indices,
            valid_cache_lengths=valid_cache_lengths,
            stop_token_ids=stop_token_ids,
            token_limits=token_limits,
            stopped=stopped,
            request_ends=request_ends,
            padding_index=padding_index,
            ended_code=ended_code,
        )
        return predict, accept_length
