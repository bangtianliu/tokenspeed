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

"""Top-k over a vocabulary-parallel head, selected around one all-gather.

``triton_vocab_shard_topk`` takes one rank's ``[rows, shard]`` logits to its
``k`` best ``(value, global id)`` pairs, packed for the all-gather: chunks of
the shard select their best in parallel, then one program per row merges the
chunks. ``triton_vocab_topk_merge`` takes every rank's pairs to the row's
sorted ``k`` best. A row's candidates are ordered by value, then by position
(shard column, or rank-major slot after the gather), lowest first. For
output logprobs the shard selection also writes the shard's final logits and
the leading columns the previous shard's logprob blocks read
(``vocab_logprobs.py``).
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.activation.triton import (
    tanh_softcap_scalars,
    tanh_softcap_value,
)
from tokenspeed_kernel.ops.sampling import (
    vocab_shard_topk_chunks,
    vocab_shard_topk_supports,
    vocab_topk_merge_supports,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

__all__ = [
    "triton_vocab_shard_topk",
    "triton_vocab_topk_merge",
    "triton_vocab_topk_merge_verify_stop",
]

# ``softcap_form`` of ``vocab_shard_topk`` as the kernel's SOFTCAP.
_SOFTCAP_FORMS = {None: 0, "sigmoid": 1, "tanh": 2}

# ``nan_policy`` of ``vocab_shard_topk`` and ``vocab_topk_merge``: whether
# NaN orders above every value, as ``torch.topk`` orders it, or below every
# value (``-inf`` included), as ``argmax`` ignores it.
NAN_POLICIES = ("largest", "ignore")


@triton.jit
def _ordered_key16(x, NAN_LAST: tl.constexpr):
    # A 16-bit float's bits as an integer that increases with its value. NaN
    # is largest (as torch.topk orders it), or with NAN_LAST the key 0 below
    # -inf's, which decodes back to a NaN.
    bits = x.to(tl.uint16, bitcast=True).to(tl.int32)
    key = tl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
    return tl.where(x != x, 0 if NAN_LAST else 0xFFFF, key)


@triton.jit
def _ordered_key32(x, NAN_LAST: tl.constexpr):
    # An fp32 value's bits as an int64 that increases with its value; NaN as
    # in ``_ordered_key16``.
    bits = x.to(tl.uint32, bitcast=True).to(tl.int64)
    key = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits | 0x80000000)
    return tl.where(x != x, 0 if NAN_LAST else 0xFFFFFFFF, key)


@triton.jit(
    do_not_specialize=[
        "n_cols",
        "chunk_cols",
        "logit_scale",
        "softcap",
        "inv_softcap",
        "vocab_start",
        "stride_mask",
        "stride_v",
        "stride_h",
        "halo_cols",
    ]
)
def _vocab_shard_topk_kernel(
    logits_ptr,
    out_ptr,
    mask_ptr,
    values_ptr,
    halo_ptr,
    stride_l,
    stride_o,
    stride_mask,
    stride_v,
    stride_h,
    n_cols,
    chunk_cols,
    logit_scale,
    softcap,
    inv_softcap,
    vocab_start,
    halo_cols,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALE: tl.constexpr,
    SOFTCAP: tl.constexpr,
    MASK: tl.constexpr,
    VALUES: tl.constexpr,
    NAN_LAST: tl.constexpr,
):
    # Program (row, chunk) writes the chunk's best K pairs at pair block
    # ``chunk`` of the row.
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    first = chunk * chunk_cols
    local = tl.arange(0, BLOCK)
    valid = (local < chunk_cols) & (first + local < n_cols)
    x = tl.load(logits_ptr + row * stride_l + first + local, mask=valid, other=0.0)
    if SCALE:
        # Rounded to the logits' dtype, as an in-place multiply would.
        x = (x.to(tl.float32) * logit_scale).to(logits_ptr.dtype.element_ty)
    if SOFTCAP == 1:
        # The logits processor's fused softcap step for step, rounded to the
        # logits' dtype as it stores them.
        capped = x.to(tl.float32) / softcap
        capped = 2 * tl.sigmoid(2 * capped) - 1
        x = (capped * softcap).to(logits_ptr.dtype.element_ty)
    elif SOFTCAP == 2:
        # ``tanh_softcap``'s steps (``(x / cap).tanh() * cap``), likewise.
        capped = tanh_softcap_value(x.to(tl.float32), inv_softcap, softcap)
        x = capped.to(logits_ptr.dtype.element_ty)
    if MASK:
        # Token bitmask in the xgrammar layout: bit c % 32 of word c // 32 of
        # the row is set when global token c is allowed.
        token = vocab_start + first + local
        word = tl.load(mask_ptr + row * stride_mask + token // 32, mask=valid, other=0)
        allowed = ((word >> (token % 32)) & 1) != 0
        x = tl.where(allowed, x, float("-inf"))
    if VALUES:
        # The final logits as the whole rows hold them: at their global
        # columns, and the shard's first ``halo_cols`` for the gather.
        col = first + local
        tl.store(values_ptr + row * stride_v + vocab_start + col, x, mask=valid)
        tl.store(
            halo_ptr + row * stride_h + col,
            x.to(tl.float32),
            mask=valid & (col < halo_cols),
        )
    # Value key above, reversed column below: the largest selection keys are
    # the largest values, lowest column first among equal ones.
    if logits_ptr.dtype.element_ty.primitive_bitwidth == 16:
        key = (_ordered_key16(x, NAN_LAST) << 15) | (BLOCK - 1 - local)
    else:
        key = (_ordered_key32(x, NAN_LAST) << 15) | (BLOCK - 1 - local)
    key = tl.where(valid, key, -1)
    # The bitonic selection keeps a power of two; the first K are the best K.
    best = tl.topk(key, K_PAD)
    col = first + BLOCK - 1 - (best & (BLOCK - 1))
    value_key = best >> 15
    if logits_ptr.dtype.element_ty.primitive_bitwidth == 16:
        bits = tl.where(value_key >= 0x8000, value_key ^ 0x8000, value_key ^ 0xFFFF)
        value = bits.to(tl.uint16).to(logits_ptr.dtype.element_ty, bitcast=True)
    else:
        bits = tl.where(
            value_key >= 0x80000000, value_key ^ 0x80000000, value_key ^ 0xFFFFFFFF
        )
        value = bits.to(tl.uint32).to(tl.float32, bitcast=True)
    slots = tl.arange(0, K_PAD)
    kept = slots < K
    out_row = out_ptr + row * stride_o + chunk * 2 * K
    tl.store(out_row + slots, value.to(tl.float32), mask=kept)
    # Global ids in fp32: exact below 2**24, which the caller checks.
    tl.store(out_row + K + slots, (col + vocab_start).to(tl.float32), mask=kept)


@register_kernel(
    "sampling",
    "vocab_shard_topk",
    name="triton_vocab_shard_topk",
    solution="triton",
    signatures=format_signatures(
        "logits", "dense", {torch.bfloat16, torch.float16, torch.float32}
    ),
    priority=Priority.PORTABLE,
)
def triton_vocab_shard_topk(
    logits: torch.Tensor,
    k: int,
    logit_scale: float | None,
    vocab_start: int,
    out: torch.Tensor,
    *,
    softcap: float | None,
    softcap_form: str | None,
    vocab_mask: torch.Tensor | None,
    values_out: torch.Tensor | None,
    halo_out: torch.Tensor | None,
    nan_policy: str,
) -> None:
    """Write each row's ``k`` best shard logits and their global ids.

    Args:
        logits: ``[M, N]`` 16-bit or fp32 logits of one vocab shard, unit
            column stride; ``vocab_shard_topk_supports`` must hold.
        k: Candidates kept per row.
        logit_scale: Multiplier applied to every logit (rounded to the logits'
            dtype) before the selection, or None.
        vocab_start: Global vocab id of shard column 0.
        out: ``[M, 2 * k]`` fp32, unit column stride: the values, then the
            global ids as exact fp32 integers, in descending value order
            (lowest column first among equal values).
        softcap: Final logit softcapping ``c`` in ``c * tanh(x / c)``, applied
            after the scale and rounded to the logits' dtype before the
            selection, or None.
        softcap_form: How the softcap computes, as the logits processor
            does: ``"sigmoid"`` (``c * (2 * sigmoid(2 x / c) - 1)``, the
            fused softcap) or ``"tanh"`` (``tanh_softcap``); None without a
            softcap.
        vocab_mask: Contiguous int32 ``[M, ceil(V / 32)]`` token bitmask over
            the whole vocabulary (bit ``t % 32`` of word ``t // 32`` set when
            token ``t`` is allowed); disallowed logits become ``-inf`` before
            the selection. None for no mask.
        values_out: ``[M, >= vocab_start + N]`` unit-column-stride tensor of
            the logits' dtype receiving the final (scaled, capped, masked)
            logits at their global columns, or None.
        halo_out: fp32 ``[M, H]`` unit-column-stride tensor receiving the
            final logits of the shard's first ``H`` columns (those past ``N``
            left as they are), or None.
        nan_policy: ``"largest"`` orders NaN above every value (as
            ``torch.topk``), ``"ignore"`` below every value, ``-inf``
            included (as ``argmax``).
    """
    if nan_policy not in NAN_POLICIES:
        raise ValueError(
            f"nan_policy must be one of {NAN_POLICIES}, got {nan_policy!r}"
        )
    rows, n_cols = logits.shape
    if not vocab_shard_topk_supports(logits.dtype, n_cols, k):
        raise ValueError(
            f"vocab shard top-k does not take {logits.dtype} [{rows}, {n_cols}], k={k}"
        )
    if logits.stride(1) != 1 or out.stride(1) != 1 or out.dtype != torch.float32:
        raise ValueError("vocab shard top-k takes unit column strides, fp32 out")
    if tuple(out.shape) != (rows, 2 * k):
        raise ValueError(f"out must be [{rows}, {2 * k}], got {tuple(out.shape)}")
    if vocab_mask is not None and (
        vocab_mask.dtype != torch.int32
        or vocab_mask.ndim != 2
        or vocab_mask.shape[0] < rows
        or vocab_mask.shape[1] * 32 < vocab_start + n_cols
        or vocab_mask.stride(1) != 1
    ):
        raise ValueError(
            f"vocab_mask must be an int32 [>= {rows}, >= "
            f"{triton.cdiv(vocab_start + n_cols, 32)}] bitmask with unit column "
            f"stride, got {vocab_mask.dtype} {tuple(vocab_mask.shape)}"
        )
    if (softcap is None) != (softcap_form is None) or (
        softcap_form not in _SOFTCAP_FORMS
    ):
        raise ValueError(f"softcap {softcap} has no form {softcap_form!r}")
    halo_cols = 0 if halo_out is None else halo_out.shape[1]
    if values_out is not None and (
        values_out.dtype != logits.dtype
        or values_out.shape[0] != rows
        or values_out.shape[1] < vocab_start + n_cols
        or values_out.stride(1) != 1
    ):
        raise ValueError(
            f"values_out must be {logits.dtype} [{rows}, >= {vocab_start + n_cols}]"
        )
    if halo_out is not None and (
        halo_out.dtype != torch.float32
        or halo_out.shape[0] != rows
        or halo_out.stride(1) != 1
    ):
        raise ValueError(f"halo_out must be fp32 [{rows}, H]")
    if (values_out is None) != (halo_out is None):
        raise ValueError("values_out and halo_out come together")
    if rows == 0:
        return
    inv_softcap, softcap32 = (
        tanh_softcap_scalars(softcap) if softcap_form == "tanh" else (1.0, softcap)
    )
    # The shard width is fixed per server, so the chunking compiles once.
    chunks = vocab_shard_topk_chunks(n_cols, k)
    chunk_cols = triton.cdiv(n_cols, chunks)
    # One chunk writes straight to out; more go through a pair block each.
    picks = out if chunks == 1 else out.new_empty((rows, chunks * 2 * k))
    _vocab_shard_topk_kernel[(rows, chunks)](
        logits,
        picks,
        vocab_mask,
        values_out,
        halo_out,
        logits.stride(0),
        picks.stride(0),
        0 if vocab_mask is None else vocab_mask.stride(0),
        0 if values_out is None else values_out.stride(0),
        0 if halo_out is None else halo_out.stride(0),
        n_cols,
        chunk_cols,
        1.0 if logit_scale is None else float(logit_scale),
        1.0 if softcap32 is None else float(softcap32),
        float(inv_softcap),
        int(vocab_start),
        halo_cols,
        K=k,
        K_PAD=triton.next_power_of_2(k),
        BLOCK=triton.next_power_of_2(chunk_cols),
        SCALE=logit_scale is not None,
        SOFTCAP=_SOFTCAP_FORMS[softcap_form],
        MASK=vocab_mask is not None,
        VALUES=values_out is not None,
        NAN_LAST=nan_policy == "ignore",
        num_warps=4,
    )
    if chunks == 1:
        return
    group = merge_group_chunks(chunks, k)
    if group < chunks:
        # Each group of chunks first keeps its best k: the best k of the row
        # are among them, and group-major, chunk-major slots keep the lowest
        # column first among equal values.
        groups = chunks // group
        merged = out.new_empty((rows * groups, 2 * k))
        _launch_merge(
            picks.view(rows * groups, group, 2 * k).transpose(0, 1),
            k,
            None,
            merged[:, k:],
            merged[:, :k],
            nan_policy,
        )
        picks, chunks = merged, groups
    # Chunk-major slots keep the lowest column first among equal values.
    _launch_merge(
        picks.view(rows, chunks, 2 * k).transpose(0, 1),
        k,
        None,
        out[:, k:],
        out[:, :k],
        nan_policy,
    )


# A row's merge sorts all of its candidates in one program. Past this many,
# groups of chunks merge first, one program per row and group, then one per
# row merges the groups: k 128 over 25 chunks (a TP4 shard of a 202048-token
# vocabulary), MI455X, 8-64 rows: 18.8 us in one level, 10.8-11.3 in two
# (groups of 5). k 64 over the same chunks (1600 candidates) merges in 7.3 us
# in one level.
_ONE_LEVEL_MAX_CANDIDATES = 2048
_GROUP_MAX_CANDIDATES = 1024


def merge_group_chunks(chunks: int, k: int) -> int:
    """Chunks per first-level merge group: the most that divide ``chunks``
    and hold at most ``_GROUP_MAX_CANDIDATES`` candidates, or ``chunks`` (one
    level) when the row's candidates fit one merge or no such divisor
    exists."""
    if chunks * k <= _ONE_LEVEL_MAX_CANDIDATES:
        return chunks
    for group in range(chunks - 1, 1, -1):
        if chunks % group == 0 and group * k <= _GROUP_MAX_CANDIDATES:
            return group
    return chunks


@triton.jit(do_not_specialize=["softcap"])
def _vocab_topk_merge_kernel(
    pairs_ptr,
    ids_ptr,
    values_ptr,
    stride_rank,
    stride_row,
    stride_ids,
    stride_values,
    softcap,
    RANKS: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    SOFTCAP: tl.constexpr,
    NAN_LAST: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.arange(0, BLOCK)
    valid = slot < RANKS * K
    rank = slot // K
    lane = slot - rank * K
    pair = pairs_ptr + row * stride_row + rank * stride_rank + lane
    value = tl.load(pair, mask=valid, other=0.0)
    # Value key above, reversed rank-major slot below: lowest slot first
    # among equal values.
    key = (_ordered_key32(value, NAN_LAST) << 16) | (BLOCK - 1 - slot)
    key = tl.where(valid, key, -1)
    best = tl.topk(key, K_PAD)
    source = BLOCK - 1 - (best & (BLOCK - 1))
    source_rank = source // K
    source_lane = source - source_rank * K
    picked = pairs_ptr + row * stride_row + source_rank * stride_rank + source_lane
    out = tl.arange(0, K_PAD)
    kept = out < K
    value = tl.load(picked, mask=kept, other=0.0)
    token = tl.load(picked + K, mask=kept, other=0.0)
    if NAN_LAST:
        # A NaN kept only where nothing else was left: no token, as argmax
        # returns -1 for an all-NaN row.
        token = tl.where(value != value, -1.0, token)
    if SOFTCAP:
        # The same steps as the logits processor's fused softcap.
        value = value / softcap
        value = 2 * tl.sigmoid(2 * value) - 1
        value = value * softcap
    tl.store(
        ids_ptr + row * stride_ids + out,
        token.to(ids_ptr.dtype.element_ty),
        mask=kept,
    )
    tl.store(values_ptr + row * stride_values + out, value, mask=kept)


@register_kernel(
    "sampling",
    "vocab_topk_merge",
    name="triton_vocab_topk_merge",
    solution="triton",
    signatures=format_signatures("pairs", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def triton_vocab_topk_merge(
    pairs: torch.Tensor,
    k: int,
    softcap: float | None,
    ids_out: torch.Tensor,
    values_out: torch.Tensor,
    nan_policy: str,
) -> None:
    """Merge every rank's ``triton_vocab_shard_topk`` pairs into each row's
    sorted ``k`` best.

    Args:
        pairs: ``[R, M, 2 * k]`` fp32 view of the gathered rank blocks, any
            rank and row strides, unit column stride.
        k: Candidates kept per row, as the shard selection kept.
        softcap: Final logit softcapping ``c`` in ``c * tanh(x / c)`` applied
            to the kept values, or None. Monotone, so it never changes which
            candidates survive.
        ids_out: Contiguous ``[M, k]`` int64 or int32 global ids, descending
            value order, lowest rank-major slot first among equal values.
        values_out: Contiguous ``[M, k]`` fp32 values, in the same order.
        nan_policy: As the shard selection took it. With ``"ignore"`` a kept
            NaN's id is -1.
    """
    if nan_policy not in NAN_POLICIES:
        raise ValueError(
            f"nan_policy must be one of {NAN_POLICIES}, got {nan_policy!r}"
        )
    ranks, rows, width = pairs.shape
    if width != 2 * k or pairs.stride(2) != 1:
        raise ValueError(f"pairs must be [R, M, {2 * k}] with unit column stride")
    if not vocab_topk_merge_supports(ranks, k):
        raise ValueError(f"vocab top-k merge does not take {ranks} ranks x {k}")
    for name, tensor, dtypes in (
        ("ids_out", ids_out, (torch.int64, torch.int32)),
        ("values_out", values_out, (torch.float32,)),
    ):
        if (
            tuple(tensor.shape) != (rows, k)
            or tensor.dtype not in dtypes
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be a contiguous [{rows}, {k}] {dtypes}")
    if rows == 0:
        return
    _launch_merge(pairs, k, softcap, ids_out, values_out, nan_policy)


def _launch_merge(
    pairs: torch.Tensor,
    k: int,
    softcap: float | None,
    ids_out: torch.Tensor,
    values_out: torch.Tensor,
    nan_policy: str,
) -> None:
    """One program per row over ``[B, M, 2 * k]`` pair blocks; ids are stored
    in ``ids_out``'s dtype (int64, or fp32 to pack them again)."""
    blocks, rows = pairs.shape[:2]
    # B and k are fixed per server, so the merge compiles once.
    _vocab_topk_merge_kernel[(rows,)](
        pairs,
        ids_out,
        values_out,
        pairs.stride(0),
        pairs.stride(1),
        ids_out.stride(0),
        values_out.stride(0),
        1.0 if softcap is None else float(softcap),
        RANKS=blocks,
        K=k,
        K_PAD=triton.next_power_of_2(k),
        BLOCK=max(triton.next_power_of_2(blocks * k), triton.next_power_of_2(k)),
        SOFTCAP=softcap is not None,
        NAN_LAST=nan_policy == "ignore",
        num_warps=1 if blocks * k <= 256 else 4,
    )


@triton.jit(
    do_not_specialize=[
        "bs",
        "stride_rank",
        "stride_row",
        "predicts_stride",
        "accept_index_row_stride",
        "accept_index_col_stride",
        "accept_token_num_stride",
        "candidates_row_stride",
        "candidates_col_stride",
        "synthetic_lengths_stride",
        "padding_index",
    ]
)
def _vocab_topk_merge_verify_stop_kernel(
    pairs_ptr,
    candidates_ptr,
    synthetic_lengths_ptr,
    predicts_ptr,
    accept_index_ptr,
    accept_token_num_ptr,
    req_pool_indices_ptr,
    valid_cache_lengths_ptr,
    stop_token_ids_ptr,
    token_limits_ptr,
    stopped_ptr,
    request_ends_ptr,
    bs,
    stride_rank,
    stride_row,
    predicts_stride,
    accept_index_row_stride,
    accept_index_col_stride,
    accept_token_num_stride,
    candidates_row_stride,
    candidates_col_stride,
    synthetic_lengths_stride,
    padding_index,
    RANKS: tl.constexpr,
    RANKS_PAD: tl.constexpr,
    NUM_DRAFT_TOKENS: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
    NUM_STOP_IDS: tl.constexpr,
    HAS_SYNTHETIC: tl.constexpr,
    ENDED: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    if req >= bs:
        return
    base = req * NUM_DRAFT_TOKENS
    stride_rank64 = stride_rank.to(tl.int64)
    stride_row64 = stride_row.to(tl.int64)
    rank_idx = tl.arange(0, RANKS_PAD)
    rank_valid = rank_idx < RANKS

    # Stage 1 + 2: parallel 2D load of all WIDTH x RANKS (value, id) pairs (512 B)
    # and register-only rank reduction + vectorized greedy chain verify.
    # Exact _ordered_key32 NAN_LAST=True tie-breaking: lowest rank wins, all-NaN -> -1.
    cols = tl.arange(0, WIDTH_PAD)
    in_width = cols < NUM_DRAFT_TOKENS
    cand_row_base = req * candidates_row_stride.to(tl.int64)
    cand_col64 = candidates_col_stride.to(tl.int64)
    pred_stride64 = predicts_stride.to(tl.int64)
    aidx_row_base = req * accept_index_row_stride.to(tl.int64)
    aidx_col64 = accept_index_col_stride.to(tl.int64)

    if HAS_SYNTHETIC:
        length = tl.minimum(
            tl.load(
                synthetic_lengths_ptr + req * synthetic_lengths_stride.to(tl.int64)
            ).to(tl.int32),
            NUM_DRAFT_TOKENS,
        )
        row_b = base + (length - 1).to(tl.int64)
        pair_b = (
            pairs_ptr + row_b * stride_row64 + rank_idx.to(tl.int64) * stride_rank64
        )
        # A zero-length row has no bonus token. Its index would be -1
        # on the first request, even when the outputs are all masked.
        has_bonus = rank_valid & (length > 0)
        val_b = tl.load(pair_b, mask=has_bonus, other=0.0)
        tok_b = tl.load(pair_b + 1, mask=has_bonus, other=0.0)
        key_b = (_ordered_key32(val_b, True) << 16) | (RANKS_PAD - 1 - rank_idx)
        key_b = tl.where(rank_valid, key_b, -1)
        best_key_b = tl.max(key_b, axis=0)
        win_b = rank_valid & (key_b == best_key_b)
        win_b_nan = (
            tl.max(tl.where(win_b, (val_b != val_b).to(tl.int32), 0), axis=0) != 0
        )
        win_b_tok = tl.sum(tl.where(win_b, tok_b, 0.0).to(tl.int32), axis=0)
        synth_target = tl.where(win_b_nan, -1, win_b_tok)

        is_prefix = cols < (length - 1)
        draft_vec = tl.load(
            candidates_ptr + cand_row_base + (cols + 1).to(tl.int64) * cand_col64,
            mask=is_prefix & in_width,
            other=0,
        ).to(tl.int32)
        tokens = tl.where(
            is_prefix, draft_vec, tl.where(cols == (length - 1), synth_target, 0)
        )
        tl.store(
            predicts_ptr + (base + cols.to(tl.int64)) * pred_stride64,
            tokens,
            mask=in_width,
        )
        idx_vec = tl.where(cols < length, (base + cols.to(tl.int64)).to(tl.int32), -1)
        tl.store(
            accept_index_ptr + aidx_row_base + cols.to(tl.int64) * aidx_col64,
            idx_vec,
            mask=in_width,
        )
        accepted = length
    else:
        valid_2d = in_width[:, None] & rank_valid[None, :]
        pair_ptrs = (
            pairs_ptr
            + (base + cols.to(tl.int64))[:, None] * stride_row64
            + rank_idx.to(tl.int64)[None, :] * stride_rank64
        )
        vals_2d = tl.load(pair_ptrs, mask=valid_2d, other=0.0)
        toks_2d = tl.load(pair_ptrs + 1, mask=valid_2d, other=0.0)
        keys_2d = (_ordered_key32(vals_2d, True) << 16) | (
            RANKS_PAD - 1 - rank_idx[None, :]
        )
        keys_2d = tl.where(valid_2d, keys_2d, -1)
        best_keys = tl.max(keys_2d, axis=1)
        win_2d = valid_2d & (keys_2d == best_keys[:, None])
        win_nan = (
            tl.max(tl.where(win_2d, (vals_2d != vals_2d).to(tl.int32), 0), axis=1) != 0
        )
        win_tok = tl.sum(tl.where(win_2d, toks_2d, 0.0).to(tl.int32), axis=1)
        tokens = tl.where(win_nan, -1, win_tok)

        cand_next = tl.load(
            candidates_ptr + cand_row_base + (cols + 1).to(tl.int64) * cand_col64,
            mask=cols < (NUM_DRAFT_TOKENS - 1),
            other=0,
        ).to(tl.int32)
        matches = (cols < (NUM_DRAFT_TOKENS - 1)) & (tokens == cand_next)
        first_mismatch = tl.min(
            tl.where(matches, NUM_DRAFT_TOKENS - 1, cols),
            axis=0,
        )
        accepted = first_mismatch + 1

        tl.store(
            predicts_ptr + (base + cols.to(tl.int64)) * pred_stride64,
            tokens,
            mask=in_width,
        )
        idx_vec = tl.where(
            cols <= first_mismatch, (base + cols.to(tl.int64)).to(tl.int32), -1
        )
        tl.store(
            accept_index_ptr + aidx_row_base + cols.to(tl.int64) * aidx_col64,
            idx_vec,
            mask=in_width,
        )

    # Stage 3: apply_stop_conditions (decode rows: num_extends == 0, num_prefill_outputs == 0).
    # Uses the register vector `tokens` populated above (no cross-lane global reload).
    slot = tl.load(req_pool_indices_ptr + req).to(tl.int64)
    live = slot != padding_index.to(tl.int64)
    valid = tl.load(valid_cache_lengths_ptr + slot, mask=live, other=0).to(tl.int32)
    limit = tl.load(token_limits_ptr + slot, mask=live, other=0).to(tl.int32)

    col_mask = live & (cols < NUM_DRAFT_TOKENS)
    tokens = tl.where(col_mask, tokens, -1)
    is_stop = tl.zeros((WIDTH_PAD,), dtype=tl.int1)
    for k in tl.static_range(NUM_STOP_IDS):
        stop_id = tl.load(
            stop_token_ids_ptr + slot * NUM_STOP_IDS + k, mask=live, other=-1
        ).to(tl.int32)
        is_stop = is_stop | ((tokens == stop_id) & (stop_id >= 0))

    first_stop = tl.min(
        tl.where(is_stop & (cols < accepted), cols, WIDTH_PAD),
        axis=0,
    )
    budget = tl.maximum(limit - valid - 1, 0)
    kept = tl.minimum(tl.minimum(accepted, first_stop + 1), budget)
    already_stopped = tl.load(stopped_ptr + slot, mask=live, other=0) != 0
    decode_stops = already_stopped | (first_stop < kept) | (kept >= budget)
    kept = tl.where(already_stopped, 0, kept)

    out_len = tl.where(live, kept, accepted)
    tl.store(
        accept_token_num_ptr + req * accept_token_num_stride.to(tl.int64),
        out_len,
    )
    tl.store(stopped_ptr + slot, decode_stops.to(tl.int1), mask=live)
    tl.store(request_ends_ptr + req, tl.where(live & decode_stops, ENDED, 0))


@register_kernel(
    "sampling",
    "vocab_topk_merge_verify_stop",
    name="triton_vocab_topk_merge_verify_stop",
    solution="triton",
    signatures=format_signatures("pairs", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def triton_vocab_topk_merge_verify_stop(
    pairs: torch.Tensor,
    candidates: torch.Tensor,
    synthetic_lengths: torch.Tensor | None,
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_lengths: torch.Tensor,
    req_pool_indices: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    stop_token_ids: torch.Tensor,
    token_limits: torch.Tensor,
    stopped: torch.Tensor,
    request_ends: torch.Tensor,
    padding_index: int,
    ended_code: int,
) -> None:
    """Fused global top-1 vocab-shard merge + greedy chain verify + decode stop conditions."""
    bs, num_draft_tokens = candidates.shape
    if bs == 0:
        return
    ranks = pairs.shape[0]
    num_stop_ids = stop_token_ids.shape[1]
    synth_ptr = synthetic_lengths if synthetic_lengths is not None else accept_lengths
    synth_stride = synthetic_lengths.stride(0) if synthetic_lengths is not None else 1
    _vocab_topk_merge_verify_stop_kernel[(bs,)](
        pairs,
        candidates,
        synth_ptr,
        predicts,
        accept_index,
        accept_lengths,
        req_pool_indices,
        valid_cache_lengths,
        stop_token_ids,
        token_limits,
        stopped,
        request_ends,
        bs,
        pairs.stride(0),
        pairs.stride(1),
        predicts.stride(0),
        accept_index.stride(0),
        accept_index.stride(1),
        accept_lengths.stride(0),
        candidates.stride(0),
        candidates.stride(1),
        synth_stride,
        padding_index,
        RANKS=ranks,
        RANKS_PAD=triton.next_power_of_2(max(ranks, 1)),
        NUM_DRAFT_TOKENS=num_draft_tokens,
        WIDTH_PAD=triton.next_power_of_2(max(num_draft_tokens, 1)),
        NUM_STOP_IDS=num_stop_ids,
        HAS_SYNTHETIC=synthetic_lengths is not None,
        ENDED=ended_code,
        num_warps=1,
    )
