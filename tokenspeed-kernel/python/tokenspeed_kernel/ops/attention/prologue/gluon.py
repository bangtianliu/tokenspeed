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

"""Projected GQA prologue: the qkv GEMM with the head steps in its epilogue (AMD gfx1250)."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.attention.prologue.triton import gqa_prologue_row_lanes
from tokenspeed_kernel.ops.attention.prologue.types import (
    GQAPrologueOutput,
    HeadKVCache,
    HeadNorm,
    ProjectedQKV,
    Rotary,
)
from tokenspeed_kernel.ops.gemm import mm_kernel_name
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import traits_problem_filter
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.workspace import zeroed_state

if current_platform().is_cdna5:
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
        DENSE_HEAD_PROLOGUE_GEMMS,
        DenseHeadPrologue,
        gluon_mm_a16w16_gqa_prologue_gfx1250,
        gluon_mm_a16w16_gqa_prologue_num_counters_gfx1250,
        supports_gluon_mm_a16w16_gqa_prologue_gfx1250,
    )

    # Rows where the one launch beat the GEMM plus triton_gqa_prologue on
    # MI455X (HIP graphs of five drafter layers, cold weights, alternating
    # rounds, K 8192): 8 and 16 rows took 0.30 to 0.67 us a layer less at 8
    # query and 1 KV head and at 16 and 2. From 32 rows one program a head
    # runs the whole epilogue after its last split and lost up to 4.6 us.
    _PROJECTED_GQA_PROLOGUE_MAX_M = 16

    def _supports_projected_gqa_prologue(
        m: int, n: int, k: int, head_dim: int, plain_mm_kernel: str
    ) -> bool:
        return m <= _PROJECTED_GQA_PROLOGUE_MAX_M and (
            supports_gluon_mm_a16w16_gqa_prologue_gfx1250(
                m, n, k, head_dim, plain_mm_kernel
            )
        )

    @register_kernel(
        "attention",
        "projected_gqa_prologue",
        name="gluon_projected_gqa_prologue_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(("hidden",), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            "problem_filter": frozenset(
                {
                    traits_problem_filter(
                        _supports_projected_gqa_prologue,
                        "m",
                        "n",
                        "k",
                        "head_dim",
                        "plain_mm_kernel",
                    )
                }
            ),
            "cos_sin_fp32": frozenset({True}),
            "has_norm": frozenset({True}),
            "kv_conv": frozenset({"none"}),
            "kv_convert": frozenset({False}),
            "kv_format": frozenset({"native"}),
            "mrope": frozenset({False}),
            "norm_offset": frozenset({0.0}),
            "partial_rotary": frozenset({False}),
            # Its GEMM repeats these kernels' tiles and split order.
            "plain_mm_kernel": frozenset(DENSE_HEAD_PROLOGUE_GEMMS),
            "query_convert": frozenset({False}),
            "relative_norm": frozenset({False}),
            "return_kv": frozenset({False}),
            "rope_style": frozenset({"neox"}),
        },
    )
    def gluon_projected_gqa_prologue_gfx1250(
        *,
        projection: ProjectedQKV,
        norm: HeadNorm,
        rotary: Rotary,
        cache: HeadKVCache,
        query_dtype: torch.dtype,
        return_kv: bool,
        enable_pdl: bool,
    ) -> GQAPrologueOutput:
        """The plain qkv GEMM with a per-head RMSNorm, NEOX RoPE and the
        native KV write in its epilogue (one launch), bit for bit the
        composite's (``gemm.mm``, then ``triton_gqa_prologue``)."""
        if enable_pdl:
            raise ValueError(
                "gluon_projected_gqa_prologue_gfx1250 does not support PDL"
            )
        if return_kv or query_dtype != projection.hidden.dtype:
            raise ValueError(
                "gluon_projected_gqa_prologue_gfx1250 returns no K/V and the query "
                "in the activation dtype"
            )
        hidden, weight = projection.hidden, projection.weight
        # The GEMM gemm.mm runs here, which the selection's plain_mm_kernel named.
        gemm = mm_kernel_name(hidden, weight)
        k_cache, v_cache = cache.k_cache, cache.v_cache
        if k_cache.ndim == 3:
            # Unpaged [slots, heads, head_dim] rows are pages of one slot.
            k_cache, v_cache = k_cache.unsqueeze(1), v_cache.unsqueeze(1)
        num_kv_heads, head_dim = k_cache.shape[-2:]
        num_q_heads = weight.shape[0] // head_dim - 2 * num_kv_heads
        q_out = torch.empty(
            (hidden.shape[0], num_q_heads * head_dim),
            dtype=hidden.dtype,
            device=hidden.device,
        )
        counters = zeroed_state(
            gluon_mm_a16w16_gqa_prologue_num_counters_gfx1250(
                hidden.shape[0], num_q_heads + 2 * num_kv_heads
            ),
            dtype=torch.int32,
            device=hidden.device,
        )
        gluon_mm_a16w16_gqa_prologue_gfx1250(
            hidden,
            weight,
            counters,
            DenseHeadPrologue(
                q_out=q_out,
                k_cache=k_cache,
                v_cache=v_cache,
                slots=cache.slots,
                q_weight=norm.q_weight,
                k_weight=norm.k_weight,
                cos_sin=rotary.cos_sin_cache,
                positions=rotary.positions,
                eps=norm.eps,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                row_lanes=gqa_prologue_row_lanes(hidden.shape[0], head_dim),
            ),
            gemm=gemm,
        )
        return GQAPrologueOutput(q=q_out, k=None, v=None)
