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

"""Tree-masked verify attention over a paged KV cache, in one portable kernel.

Correctness first (``TOKENSPEED_DFLASH_TREE``): one program per verify row and
query head reads the row's visible keys straight from the paged cache, so it
needs no prefix/window cascade and takes what the gfx1250 verify path serves:
an FP8 (E4M3, unscaled or per-tensor scaled) or BF16 cache, GQA, sliding
window layers and arbitrary page strides (token- or head-major pages).

Request ``b`` has ``L = seq_lens[b]`` keys, the last ``N`` of them its verify
window (node ``j`` at key ``P + j``, ``P = L - N``). Row ``r`` (node ``r``)
sits at position ``P + depth[r]`` (``depth = popcount(mask) - 1``) and sees
prefix keys ``[max(0, P + depth - window_left), P)`` (all of ``[0, P)`` for
``window_left < 0``) and the window keys its ancestor-or-self mask names. A
chain-shaped mask is the causal verify.
"""

from __future__ import annotations

import os

import torch

from tokenspeed.runtime.utils.triton import tl, triton

__all__ = [
    "dflash_tree_chain_control",
    "dflash_tree_children",
    "dflash_tree_enabled",
    "dflash_tree_fused_build",
    "dflash_tree_native",
    "tree_verify_paged_attention",
    "tree_verify_reference",
]


def dflash_tree_enabled() -> bool:
    """``TOKENSPEED_DFLASH_TREE=1``: verify DFlash2's lattice as a token tree."""
    return os.environ.get("TOKENSPEED_DFLASH_TREE", "0") == "1"


def dflash_tree_native() -> bool:
    """``TOKENSPEED_DFLASH_TREE_NATIVE`` (default 1): run the tree verify in the
    chain's native decode kernel with an ancestor mask where one serves it
    (gfx1250 paged decode); 0 keeps the portable Triton kernel below."""
    return os.environ.get("TOKENSPEED_DFLASH_TREE_NATIVE", "1") == "1"


def dflash_tree_fused_build() -> bool:
    """``TOKENSPEED_DFLASH_TREE_FUSED_BUILD`` (default 1): build the tree in one
    Triton kernel (``build_lattice_tree_fused``) rather than torch ops."""
    return os.environ.get("TOKENSPEED_DFLASH_TREE_FUSED_BUILD", "1") == "1"


def dflash_tree_chain_control() -> bool:
    """``TOKENSPEED_DFLASH_TREE_CHAIN=1``: run the tree machinery on the chain walk's path."""
    return os.environ.get("TOKENSPEED_DFLASH_TREE_CHAIN", "0") == "1"


def dflash_tree_children() -> int:
    """Lanes each node offers (``TOKENSPEED_DFLASH_TREE_TOPK``, default 4)."""
    return int(os.environ.get("TOKENSPEED_DFLASH_TREE_TOPK", "4"))


@triton.jit
def _tree_verify_attn_kernel(
    q_ptr,
    s_q_row,
    s_q_head,
    k_ptr,
    s_k_page,
    s_k_slot,
    s_k_head,
    v_ptr,
    s_v_page,
    s_v_slot,
    s_v_head,
    page_table_ptr,
    s_pt,
    seq_lens_ptr,
    mask_ptr,
    out_ptr,
    s_o_row,
    s_o_head,
    sm_scale,
    k_scale,
    v_scale,
    window_left,
    N: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    b = row // N
    kv_head = head // GROUP
    total = tl.load(seq_lens_ptr + b).to(tl.int64)
    prefix = total - N
    mask = tl.load(mask_ptr + row).to(tl.int64)
    depth = -1
    for j in tl.static_range(N):
        depth += ((mask >> j) & 1).to(tl.int32)
    qpos = prefix + depth
    lo = tl.where(window_left >= 0, tl.maximum(qpos - window_left, 0), 0).to(tl.int64)

    d = tl.arange(0, D)
    q = tl.load(q_ptr + row.to(tl.int64) * s_q_row + head * s_q_head + d).to(tl.float32)
    q = q * sm_scale

    m_i = tl.full((), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((), dtype=tl.float32)
    acc = tl.zeros((D,), dtype=tl.float32)
    start0 = (lo // BLOCK) * BLOCK
    for start in range(start0, total, BLOCK):
        pos = start + tl.arange(0, BLOCK).to(tl.int64)
        in_range = pos < total
        in_prefix = (pos >= lo) & (pos < prefix)
        in_window = (pos >= prefix) & in_range
        bit = tl.where(in_window, pos - prefix, 0)
        visible = in_prefix | (in_window & (((mask >> bit) & 1) != 0))
        page = tl.load(
            page_table_ptr + b * s_pt + pos // PAGE, mask=in_range, other=0
        ).to(tl.int64)
        slot = pos % PAGE
        k_off = page * s_k_page + slot * s_k_slot + kv_head * s_k_head
        k = tl.load(
            k_ptr + k_off[:, None] + d[None, :], mask=visible[:, None], other=0.0
        ).to(tl.float32)
        s = tl.sum(k * q[None, :], axis=1) * k_scale
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        # A block with no visible key leaves the state as it was.
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(s - m_safe)
        v_off = page * s_v_page + slot * s_v_slot + kv_head * s_v_head
        v = tl.load(
            v_ptr + v_off[:, None] + d[None, :], mask=visible[:, None], other=0.0
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0) * v_scale
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new
    out = acc / tl.where(l_i > 0, l_i, 1.0)
    tl.store(
        out_ptr + row.to(tl.int64) * s_o_row + head * s_o_head + d,
        out.to(out_ptr.dtype.element_ty),
    )


def tree_verify_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    mask: torch.Tensor,
    num_nodes: int,
    sm_scale: float,
    window_left: int = -1,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Tree verify attention.

    Args:
        q: ``[bs * N, Hq, D]`` queries (any float dtype; FP8 is widened).
        k_cache, v_cache: ``[pages, page_size, Hkv, D]`` (any strides, unit
            inner stride).
        page_table: ``[bs, max_pages]`` page ids.
        seq_lens: ``[bs]`` keys per request, the window included.
        mask: ``[bs * N]`` int64 ancestor-or-self bitmask per row.
        num_nodes: ``N``.
        window_left: earlier positions still visible (``-1``: full history);
            must be ``-1`` or at least ``N`` (ancestors always visible).

    Returns:
        ``[bs * N, Hq, D]`` in ``out_dtype``.
    """
    rows, hq, dim = q.shape
    if 0 <= window_left < num_nodes:
        raise ValueError("tree verify needs window_left < 0 or >= num_nodes")
    if k_cache.stride(-1) != 1 or v_cache.stride(-1) != 1 or q.stride(-1) != 1:
        raise ValueError("tree verify reads unit-stride head dims")
    hkv = k_cache.shape[2]
    out = torch.empty((rows, hq, dim), dtype=out_dtype, device=q.device)
    if rows == 0:
        return out
    _tree_verify_attn_kernel[(rows, hq)](
        q,
        q.stride(0),
        q.stride(1),
        k_cache,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache,
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        page_table,
        page_table.stride(0),
        seq_lens,
        mask,
        out,
        out.stride(0),
        out.stride(1),
        float(sm_scale),
        float(k_scale),
        float(v_scale),
        int(window_left),
        N=num_nodes,
        GROUP=hq // hkv,
        D=dim,
        PAGE=k_cache.shape[1],
        BLOCK=64,
    )
    return out


def tree_verify_reference(
    q,
    k_cache,
    v_cache,
    page_table,
    seq_lens,
    mask,
    num_nodes,
    sm_scale,
    window_left=-1,
    k_scale=1.0,
    v_scale=1.0,
) -> torch.Tensor:
    """FP32 torch reference of :func:`tree_verify_paged_attention`."""
    rows, hq, dim = q.shape
    hkv = k_cache.shape[2]
    group = hq // hkv
    page = k_cache.shape[1]
    out = torch.zeros((rows, hq, dim), dtype=torch.float32, device=q.device)
    for row in range(rows):
        b = row // num_nodes
        total = int(seq_lens[b])
        prefix = total - num_nodes
        m = int(mask[row])
        depth = bin(m & ((1 << num_nodes) - 1)).count("1") - 1
        qpos = prefix + depth
        lo = 0 if window_left < 0 else max(0, qpos - window_left)
        keys = list(range(lo, prefix)) + [
            prefix + j for j in range(num_nodes) if (m >> j) & 1
        ]
        pos = torch.tensor(keys, dtype=torch.long, device=q.device)
        pages = page_table[b, pos // page].long()
        slots = pos % page
        k = k_cache[pages, slots].float() * k_scale  # [n, hkv, d]
        v = v_cache[pages, slots].float() * v_scale
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        qq = q[row].float()  # [hq, d]
        s = torch.einsum("hd,nhd->hn", qq, k) * sm_scale
        p = torch.softmax(s, dim=-1)
        out[row] = torch.einsum("hn,nhd->hd", p, v)
    return out
