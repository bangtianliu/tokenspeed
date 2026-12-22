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

"""Commit drafted next-round candidate token rows and mark slots ready in one launch."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
)


@triton.jit(do_not_specialize=["next_stride", "map_stride"])
def _commit_draft_candidates_kernel(
    req_pool_indices_ptr,
    next_tokens_ptr,
    future_input_map_ptr,
    spec_candidates_ready_ptr,
    next_stride,
    map_stride,
    width: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    pool_idx = tl.load(req_pool_indices_ptr + req_idx).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    vals = tl.load(
        next_tokens_ptr + req_idx * next_stride + cols,
        mask=mask,
        other=0,
    ).to(tl.int32)
    tl.store(
        future_input_map_ptr + pool_idx * map_stride + cols,
        vals,
        mask=mask,
    )
    tl.store(spec_candidates_ready_ptr + pool_idx, 1)


_COMMIT_SIGNATURES = tuple(
    format_signature(
        req_pool_indices=dense_tensor_format(torch.int64),
        next_tokens=dense_tensor_format(dt),
        future_input_map=dense_tensor_format(torch.int32),
        spec_candidates_ready=dense_tensor_format(torch.bool),
    )
    for dt in (torch.int32, torch.int64)
)


@register_kernel(
    "metadata",
    "commit_draft_candidates",
    name="torch_commit_draft_candidates",
    solution="torch",
    capability=CapabilityRequirement(),
    signatures=_COMMIT_SIGNATURES,
    priority=Priority.PORTABLE - 1,
)
def torch_commit_draft_candidates(
    req_pool_indices: torch.Tensor,
    next_tokens: torch.Tensor,
    future_input_map: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
) -> None:
    """CPU/PyTorch implementation of ``commit_draft_candidates``."""
    if req_pool_indices.numel() == 0:
        return
    future_input_map[req_pool_indices] = next_tokens.to(torch.int32)
    spec_candidates_ready.index_fill_(0, req_pool_indices, True)


@register_kernel(
    "metadata",
    "commit_draft_candidates",
    name="triton_commit_draft_candidates",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd", "ascend"})),
    signatures=_COMMIT_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_commit_draft_candidates(
    req_pool_indices: torch.Tensor,
    next_tokens: torch.Tensor,
    future_input_map: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
) -> None:
    """Write ``next_tokens`` into ``future_input_map[req_pool_indices]`` and mark slots ready.

    ``req_pool_indices`` must hold unique slot indices; duplicate indices race on GPU.
    """
    num_requests = req_pool_indices.shape[0]
    if num_requests == 0:
        return
    width = next_tokens.shape[1]
    _commit_draft_candidates_kernel[(num_requests,)](
        req_pool_indices,
        next_tokens,
        future_input_map,
        spec_candidates_ready,
        next_tokens.stride(0),
        future_input_map.stride(0),
        width=width,
        BLOCK_SIZE=triton.next_power_of_2(width),
    )


def commit_draft_candidates(
    req_pool_indices: torch.Tensor,
    next_tokens: torch.Tensor,
    future_input_map: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
) -> None:
    """Commit drafted next-round inputs and set ``spec_candidates_ready`` in one launch.

    ``req_pool_indices`` must hold unique slot indices; duplicate indices race on GPU.

    Args:
        req_pool_indices: Contiguous 1-D int64 slot indices ``[num_requests]``.
        next_tokens: 2-D int32 or int64 drafted token ids ``[num_requests, width]``
            with unit inner stride.
        future_input_map: 2-D int32 destination table ``[pool_slots, width]``
            with unit inner stride.
        spec_candidates_ready: Contiguous 1-D bool readiness flags ``[pool_slots]``.
    """
    if req_pool_indices.ndim != 1 or not req_pool_indices.is_contiguous():
        raise ValueError("req_pool_indices must be a contiguous 1-D tensor")
    if next_tokens.ndim != 2 or next_tokens.stride(1) != 1:
        raise ValueError("next_tokens must be a 2-D tensor with unit inner stride")
    if future_input_map.ndim != 2 or future_input_map.stride(1) != 1:
        raise ValueError("future_input_map must be a 2-D tensor with unit inner stride")
    if spec_candidates_ready.ndim != 1 or not spec_candidates_ready.is_contiguous():
        raise ValueError("spec_candidates_ready must be a contiguous 1-D tensor")
    if next_tokens.shape[0] != req_pool_indices.shape[0]:
        raise ValueError(
            "next_tokens and req_pool_indices must have matching row count"
        )
    if next_tokens.shape[1] != future_input_map.shape[1]:
        raise ValueError("next_tokens and future_input_map must have matching width")
    kernel = select_kernel(
        "metadata",
        "commit_draft_candidates",
        format_signature(
            req_pool_indices=dense_tensor_format(req_pool_indices.dtype),
            next_tokens=dense_tensor_format(next_tokens.dtype),
            future_input_map=dense_tensor_format(future_input_map.dtype),
            spec_candidates_ready=dense_tensor_format(spec_candidates_ready.dtype),
        ),
        # Kernel-package CPU dispatch idiom (same as ops/moe/block_scaled.py):
        # route non-CUDA tensors to the registered torch solution.
        solution="torch" if not req_pool_indices.is_cuda else None,
    )
    kernel(req_pool_indices, next_tokens, future_input_map, spec_candidates_ready)
