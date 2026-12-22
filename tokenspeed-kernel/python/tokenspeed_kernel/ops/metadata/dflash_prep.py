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

"""Fused DFlash decode preparation: draft prefix/positions, block seq_lens, and KV write locations."""

import torch

from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)


@triton.jit(
    do_not_specialize=[
        "bs",
        "max_draft_prefix",
        "anchor_vocab_limit",
        "spec_num_tokens",
        "max_context_len",
        "expansion",
        "num_groups",
        "stride_g",
        "stride_b",
        "max_num_pages",
        "out_stride_g",
        "block_ids_stride",
    ]
)
def _dflash_prepare_decode_and_locations_kernel(
    output_tokens_ptr,
    accept_lengths_ptr,
    req_pool_indices_ptr,
    valid_cache_lengths_ptr,
    draft_seq_lens_ptr,
    block_end_lens_ptr,
    block_ids_ptr,
    block_positions_ptr,
    anchor_token_ids_ptr,
    decode_seq_lens_ptr,
    tables_ptr,
    page_sizes_ptr,
    decode_locs_ptr,
    bs,
    max_draft_prefix,
    anchor_vocab_limit,
    spec_num_tokens,
    max_context_len,
    expansion,
    num_groups,
    stride_g,
    stride_b,
    max_num_pages,
    out_stride_g,
    block_ids_stride,
    VERIFY_WIDTH: tl.constexpr,
    DRAFT_QUERY_WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    WRITE_ANCHOR_IDS: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    if req >= bs:
        return

    # 1. dflash_prepare_decode
    pool_idx = tl.load(req_pool_indices_ptr + req).to(tl.int64)
    accept_len = tl.load(accept_lengths_ptr + req).to(tl.int64)
    old_len = tl.load(valid_cache_lengths_ptr + pool_idx).to(tl.int64)
    prefix_len64 = tl.minimum(old_len + accept_len, max_draft_prefix.to(tl.int64))
    prefix_len = prefix_len64.to(tl.int32)
    block_end = (prefix_len64 + DRAFT_QUERY_WIDTH).to(tl.int32)
    tl.store(draft_seq_lens_ptr + req, prefix_len)
    tl.store(block_end_lens_ptr + req, block_end)

    safe_accept = tl.minimum(tl.maximum(accept_len, 1), VERIFY_WIDTH)
    current_token = tl.load(
        output_tokens_ptr + req * VERIFY_WIDTH + safe_accept - 1
    )
    tl.store(block_ids_ptr + req * block_ids_stride.to(tl.int64), current_token)
    if WRITE_ANCHOR_IDS:
        anchor_id = tl.minimum(
            tl.maximum(current_token.to(tl.int64), 0), anchor_vocab_limit.to(tl.int64)
        )
        tl.store(anchor_token_ids_ptr + req, anchor_id)

    offsets = tl.arange(0, BLOCK_WIDTH)
    w_mask = offsets < DRAFT_QUERY_WIDTH
    tl.store(
        block_positions_ptr + req * DRAFT_QUERY_WIDTH + offsets,
        prefix_len + offsets,
        mask=w_mask,
    )

    # 2. fill_block_decode_seq_lens (clamped broadcast to expansion entries)
    clamped_end = tl.minimum(tl.maximum(block_end, spec_num_tokens), max_context_len)
    exp_base = req * expansion.to(tl.int64)
    for e in tl.range(0, expansion):
        tl.store(decode_seq_lens_ptr + exp_base + e, clamped_end)

    # 3. publish_draft_step_locations (_decode_locs_kernel for window cache_start..cache_start+W-1)
    pos = tl.maximum(prefix_len64 + offsets.to(tl.int64), 0)
    out_req_base = req * DRAFT_QUERY_WIDTH
    stride_g64 = stride_g.to(tl.int64)
    stride_b64 = stride_b.to(tl.int64)
    out_stride_g64 = out_stride_g.to(tl.int64)
    max_pages64 = max_num_pages.to(tl.int64)
    for g in tl.range(0, num_groups):
        g64 = g.to(tl.int64)
        page_size = tl.load(page_sizes_ptr + g64).to(tl.int64)
        page_idx = pos // page_size
        overflow = page_idx >= max_pages64
        safe_page_idx = tl.minimum(page_idx, max_pages64 - 1)
        page = tl.load(
            tables_ptr + g64 * stride_g64 + req * stride_b64 + safe_page_idx,
            mask=w_mask,
            other=0,
        ).to(tl.int64)
        loc = page * page_size + pos % page_size
        loc = tl.where(overflow | (page <= 0), 0, loc)
        tl.store(
            decode_locs_ptr + g64 * out_stride_g64 + out_req_base + offsets,
            loc,
            mask=w_mask,
        )


@register_kernel(
    "metadata",
    "dflash_prepare_decode_and_locations",
    name="triton_dflash_prepare_decode_and_locations",
    solution="triton",
    signatures=format_signatures(
        "output_tokens", "dense", {torch.int32, torch.int64}
    ),
    priority=Priority.PORTABLE,
)
def triton_dflash_prepare_decode_and_locations(
    output_tokens: torch.Tensor,
    accept_lengths: torch.Tensor,
    req_pool_indices: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    draft_seq_lens: torch.Tensor,
    block_end_lens: torch.Tensor,
    block_ids: torch.Tensor,
    block_positions: torch.Tensor,
    anchor_token_ids: torch.Tensor | None,
    decode_seq_lens: torch.Tensor,
    tables: torch.Tensor,
    page_sizes: torch.Tensor,
    decode_locs: torch.Tensor,
    verify_width: int,
    draft_query_width: int,
    max_draft_prefix: int,
    anchor_vocab_limit: int,
    spec_num_tokens: int,
    max_context_len: int,
    expansion: int,
) -> None:
    """Fused Triton implementation of DFlash decode prep + block seq_lens + KV locations."""
    bs = req_pool_indices.shape[0]
    if bs == 0:
        return
    num_groups = tables.shape[0]
    max_num_pages = tables.shape[2]
    block_width = triton.next_power_of_2(max(draft_query_width, 1))
    anchor_ptr = anchor_token_ids if anchor_token_ids is not None else req_pool_indices
    _dflash_prepare_decode_and_locations_kernel[(bs,)](
        output_tokens,
        accept_lengths,
        req_pool_indices,
        valid_cache_lengths,
        draft_seq_lens,
        block_end_lens,
        block_ids,
        block_positions,
        anchor_ptr,
        decode_seq_lens,
        tables,
        page_sizes,
        decode_locs,
        bs,
        max_draft_prefix,
        anchor_vocab_limit,
        spec_num_tokens,
        max_context_len,
        expansion,
        num_groups,
        tables.stride(0),
        tables.stride(1),
        max_num_pages,
        decode_locs.stride(0),
        block_ids.stride(0),
        VERIFY_WIDTH=verify_width,
        DRAFT_QUERY_WIDTH=draft_query_width,
        BLOCK_WIDTH=block_width,
        WRITE_ANCHOR_IDS=anchor_token_ids is not None,
    )


def dflash_prepare_decode_and_locations(
    output_tokens: torch.Tensor,
    accept_lengths: torch.Tensor,
    req_pool_indices: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    draft_seq_lens: torch.Tensor,
    block_end_lens: torch.Tensor,
    block_ids: torch.Tensor,
    block_positions: torch.Tensor,
    anchor_token_ids: torch.Tensor | None,
    decode_seq_lens: torch.Tensor,
    tables: torch.Tensor,
    page_sizes: torch.Tensor,
    decode_locs: torch.Tensor,
    verify_width: int,
    draft_query_width: int,
    max_draft_prefix: int,
    anchor_vocab_limit: int,
    spec_num_tokens: int,
    max_context_len: int,
    expansion: int,
) -> None:
    """Dispatch fused DFlash decode prep + block seq_lens + KV locations via registry."""
    kernel = select_kernel(
        "metadata",
        "dflash_prepare_decode_and_locations",
        format_signature(output_tokens=dense_tensor_format(output_tokens.dtype)),
    )
    kernel(
        output_tokens,
        accept_lengths,
        req_pool_indices,
        valid_cache_lengths,
        draft_seq_lens,
        block_end_lens,
        block_ids,
        block_positions,
        anchor_token_ids,
        decode_seq_lens,
        tables,
        page_sizes,
        decode_locs,
        verify_width,
        draft_query_width,
        max_draft_prefix,
        anchor_vocab_limit,
        spec_num_tokens,
        max_context_len,
        expansion,
    )
