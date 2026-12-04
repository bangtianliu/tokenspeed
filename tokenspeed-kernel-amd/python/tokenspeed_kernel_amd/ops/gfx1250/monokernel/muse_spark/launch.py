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

"""Host launch of one Muse Spark TP4 layer step on gfx1250
(``layer.gluon_muse_spark_layer_gfx1250``) from packed weights
(``weights.pack_layer``) and one step's operands."""

from __future__ import annotations

import functools
import re

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import mailbox
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import (
    attention,
    dims,
    layer,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.weights import (
    HEAD_DIM,
    HIDDEN,
    KV_HEADS,
    OWNED,
    WORLD,
    LayerWeights,
)

MAX_ROWS = layer.MAX_ROWS


@functools.lru_cache(maxsize=None)
def layer_plan(full: bool, rows: int, chain: int) -> Plan:
    """The plan of one launch: one per (kind of layer, rows, chain), a
    compile-time argument of the kernel."""
    return layer.layer_plan(full=full, rows=rows, chain=chain)


def scratch_pairs(full: bool, max_rows: int) -> int:
    """The int64 mailbox pairs that launches of 1 to ``max_rows`` rows of a
    layer of this kind need. The scratch depends on the rows, not on how they
    chain, and every plan lays the regions out alike (sized for the full
    layer's splits), so one scratch serves both kinds of layer."""
    return max(
        layer_plan(full, rows, rows).scratch_pairs for rows in range(1, max_rows + 1)
    )


def check_no_spills(amdgcn: str) -> None:
    """Raise if the compiled layer spills registers to scratch: a gfx1250
    monokernel that spills miscompiles (lanes of a mailbox put go missing,
    so a peer's poll never sees its tag and the launch hangs, then traps)."""
    sizes = [int(n) for n in re.findall(r"ScratchSize: (\d+)", amdgcn)]
    if not sizes or max(sizes) > 0:
        raise RuntimeError(
            f"the Muse Spark gfx1250 layer spills registers (ScratchSize {sizes}); "
            "a spilling monokernel miscompiles on gfx1250"
        )


def _check(name: str, t: torch.Tensor, shape: tuple, dtypes: tuple) -> None:
    if tuple(t.shape) != shape or t.dtype not in dtypes or not t.is_contiguous():
        raise ValueError(
            f"{name}: expected contiguous {' or '.join(map(str, dtypes))} {shape}, "
            f"got {t.dtype} {tuple(t.shape)} (contiguous: {t.is_contiguous()})"
        )


def launch_gluon_muse_spark_layer_gfx1250(
    weights: LayerWeights,
    *,
    scratch: torch.Tensor,
    step: torch.Tensor,
    peer_bases: torch.Tensor,
    layer_index: int,
    chain: int,
    whole_rows: bool,
    stuck_rec: torch.Tensor | None,
    h: torch.Tensor,
    a: torch.Tensor,
    h_out: torch.Tensor,
    a_out: torch.Tensor,
    seq_len: torch.Tensor,
    slot: torch.Tensor,
    page_table: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cos_sin: torch.Tensor | None,
    compile_only: bool,
) -> None:
    """One step of one rank's layer for the rows of whole requests (a decode
    row each, or a speculative verify's ``chain`` consecutive tokens), on
    every rank of the TP4 group at once (the launches exchange values).

    Args:
        weights: From ``weights.pack_layer``.
        scratch: int64 mailbox scratch of at least ``scratch_pairs`` of the
            layer's rows, on the Iris symmetric heap.
        step: int32 ``[1]`` counter that changes once per forward.
        peer_bases: int64 ``[4]`` Iris heap bases of the group's ranks.
        layer_index: Decoder layer index, below 64; consecutive launches
            alternate its parity.
        chain: Tokens a request: 1 for decode, ``k + 1`` for a verify.
        whole_rows: Store whole residual rows on every rank (for a next
            layer on the regular path, which reads whole rows), not the
            owned columns (for a next launch).
        stuck_rec: None, or the host-visible int64 stuck-poll record buffer
            (``gfx950.monokernel.stuck.stuck_buffer`` of ``layer.GRID``
            CTAs of ``layer.WAVES`` waves): a poll that gives up writes what
            it waited for there before the launch traps.
        h: FP32 ``[rows, 2048]``: the rank's owned residual columns.
        a, a_out: BF16 ``[rows, 8192]``: the layer's attention input and
            the next layer's.
        h_out: FP32: the residual after the layer, whole ``[rows, 8192]``
            rows with ``whole_rows``, else the owned columns ``[rows,
            2048]``.
        seq_len: int32 ``[rows]``: each row's length including its token.
        slot: int32 or int64 ``[rows]``: each token's KV cache slot.
        page_table: int32 ``[requests, pages]`` page tables, 64 tokens a page.
        k_cache, v_cache: BF16 or FP8 e4m3 (unit scale) ``[slots, 4, 64]``.
        cos_sin: FP32 ``[positions, 64]`` rotary table (cos, then sin) for
            a sliding layer; None for a full-attention (NoPE) layer, which
            does not read it.
        compile_only: Only compile the launch, without running it: the caller
            compiles on every rank, synchronizes them, then launches (a
            launch polls its peers for about a minute before it traps).
    """
    rows = a.shape[0]
    if not 1 <= rows <= MAX_ROWS or chain < 1 or rows % chain:
        raise ValueError(
            f"a launch serves 1 to {MAX_ROWS} rows of whole requests, got {rows} "
            f"rows of requests of {chain}"
        )
    f32, bf16 = (torch.float32,), (torch.bfloat16,)
    _check("h", h, (rows, OWNED), f32)
    _check("h_out", h_out, (rows, HIDDEN if whole_rows else OWNED), f32)
    _check("a", a, (rows, HIDDEN), bf16)
    _check("a_out", a_out, (rows, HIDDEN), bf16)
    _check("seq_len", seq_len, (rows,), (torch.int32,))
    _check("slot", slot, (rows,), (torch.int32, torch.int64))
    _check("peer_bases", peer_bases, (WORLD,), (torch.int64,))
    if page_table.ndim != 2 or page_table.shape[0] != rows // chain:
        raise ValueError(
            f"page_table: expected [{rows // chain}, pages], got "
            f"{tuple(page_table.shape)}"
        )
    if page_table.dtype != torch.int32 or page_table.stride(1) != 1:
        raise ValueError("page_table: expected int32 rows of unit stride")
    kv = (k_cache.shape[1:], v_cache.shape[1:])
    if kv != ((KV_HEADS, HEAD_DIM),) * 2 or k_cache.dtype != v_cache.dtype:
        raise ValueError(
            f"k_cache, v_cache: expected [slots, {KV_HEADS}, {HEAD_DIM}] of one "
            f"dtype, got {k_cache.dtype} {tuple(k_cache.shape)} and "
            f"{v_cache.dtype} {tuple(v_cache.shape)}"
        )
    if k_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(f"KV cache: BF16 or FP8 e4m3, not {k_cache.dtype}")
    if cos_sin is None:
        if not weights.full:
            raise ValueError("cos_sin: a sliding layer rotates q and k")
        # The kernel offsets the table pointer but a NoPE layer never loads
        # through it: any FP32 tensor fills the operand.
        cos_sin = h_out
    else:
        _check("cos_sin", cos_sin, (cos_sin.shape[0], HEAD_DIM), f32)
    if stuck_rec is not None and (
        tuple(stuck_rec.shape) != (layer.STUCK_ROWS, mailbox.STUCK_WORDS)
        or stuck_rec.dtype != torch.int64
    ):
        raise ValueError(
            f"stuck_rec: expected int64 [{layer.STUCK_ROWS}, "
            f"{mailbox.STUCK_WORDS}], got {stuck_rec.dtype} "
            f"{tuple(stuck_rec.shape)}"
        )
    plan = layer_plan(weights.full, rows, chain)
    if scratch.dtype != torch.int64 or scratch.numel() < plan.scratch_pairs:
        raise ValueError(
            f"scratch: int64 of at least {plan.scratch_pairs} pairs, got "
            f"{scratch.dtype} {scratch.numel()}"
        )
    attn_ops, table_stride, moe_ops, expert_ops = weights.kernel_args(
        h=h,
        a=a,
        seq_len=seq_len,
        slot=slot,
        page_table=page_table,
        k_cache=k_cache,
        v_cache=v_cache,
        cos_sin=cos_sin,
        h_out=h_out,
        a_out=a_out,
    )
    args = (
        scratch,
        step,
        layer_index,
        peer_bases,
        attn_ops,
        table_stride,
        moe_ops,
        expert_ops,
        plan.key,
        weights.rank,
        attention.FULL_SPLITS if weights.full else attention.SLIDING_SPLITS,
        0 if weights.full else layer.WINDOW,
        # The sliding layers rotate q and k; the full-attention ones are NoPE.
        not weights.full,
        whole_rows,
        stuck_rec,
    )
    if compile_only:
        kernel = layer.gluon_muse_spark_layer_gfx1250.warmup(
            *args,
            grid=(plan.grid,),
            num_warps=dims.NUM_WARPS,
            **extern_compile_options(),
        )
        check_no_spills(kernel.asm["amdgcn"])
        return
    layer.gluon_muse_spark_layer_gfx1250[(plan.grid,)](
        *args, num_warps=dims.NUM_WARPS, **extern_compile_options()
    )


__all__ = [
    "MAX_ROWS",
    "launch_gluon_muse_spark_layer_gfx1250",
    "layer_plan",
    "scratch_pairs",
]
