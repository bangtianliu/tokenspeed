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

"""Registration shims for AMD Gluon MHA attention kernels."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.workspace import zeroed_state

if current_platform().is_amd:
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (
        launch_gluon_mha_decode_balanced_gfx950 as _decode_balanced_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (
        launch_gluon_mha_decode_gfx950 as _decode_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (
        launch_gluon_mha_decode_schedule_gfx950 as _decode_schedule_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.extend import (
        launch_gluon_mha_extend_gfx950 as _extend_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.extend import (
        warmup_gluon_mha_extend_gfx950 as _extend_warmup_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.prefill import (
        launch_gluon_mha_prefill_gfx950 as _prefill_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.decode import (
        launch_gluon_mha_decode_gfx1250 as _decode_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.paged_decode import (
        gluon_mha_decode_paged_num_counters_gfx1250 as _decode_paged_num_counters,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.paged_decode import (
        launch_gluon_mha_decode_paged_gfx1250 as _decode_paged_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.paged_decode import (
        warm_gluon_mha_decode_paged_reduce_gfx1250 as _warm_decode_paged_reduce_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.paged_extend import (
        launch_gluon_mha_extend_paged_gfx1250 as _extend_paged_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.paged_extend import (
        warm_gluon_mha_extend_paged_gfx1250 as _warm_extend_paged_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.prefill import (
        launch_gluon_mha_prefill_gfx1250 as _prefill_gfx1250_impl,
    )

    @register_kernel(
        "attention",
        "mha_decode_with_kvcache",
        name="gluon_mha_decode_gfx950",
        solution="gluon",
        features={"rmsnorm_output_gate", "uniform_row_groups"},
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        # Above the balanced-schedule decode, which only calls with a
        # schedule select.
        priority=Priority.SPECIALIZED + 1,
        traits={
            "head_dim": frozenset({64, 128, 256}),
            "page_size": frozenset({64}),
            # A plain sliding mask cannot keep leading tokens visible outside the
            # window; an undeclared trait would serve every value and hand this
            # leaf a window_sink it does not take.
            "window_sink": frozenset({False}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "sinks": frozenset({False, True}),
            "sliding_window": frozenset({False, True}),
        },
    )
    def gluon_mha_decode_gfx950(*args, enable_pdl: bool = False, **kwargs):
        return _decode_impl(*args, **kwargs)

    # The balanced-schedule decode: full attention split by a schedule that
    # mha_decode_schedule computes from the lengths once per step. It reads
    # one (the split_schedule feature); the split grid ranks above it, so
    # calls without a schedule keep that.
    _BALANCED_GFX950 = dict(
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        traits={
            "head_dim": frozenset({64, 128, 256}),
            "page_size": frozenset({64}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "sinks": frozenset({False, True}),
            "sliding_window": frozenset({False}),
        },
    )

    @register_kernel(
        "attention",
        "mha_decode_with_kvcache",
        name="gluon_mha_decode_balanced_gfx950",
        features={"split_schedule", "rmsnorm_output_gate"},
        priority=Priority.SPECIALIZED,
        **_BALANCED_GFX950,
    )
    def gluon_mha_decode_balanced_gfx950(*args, enable_pdl: bool = False, **kwargs):
        return _decode_balanced_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mha_decode_schedule",
        name="gluon_mha_decode_schedule_gfx950",
        priority=Priority.SPECIALIZED,
        **_BALANCED_GFX950,
    )
    def gluon_mha_decode_schedule_gfx950(**kwargs):
        return _decode_schedule_impl(**kwargs)

    @register_kernel(
        "attention",
        "mha_decode_with_kvcache",
        name="gluon_mha_decode_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset({1}),
            "head_dim": frozenset({64, 128}),
            "page_size": frozenset({64, 128}),
            # A plain sliding mask cannot keep leading tokens visible outside the
            # window; an undeclared trait would serve every value and hand this
            # leaf a window_sink it does not take.
            "window_sink": frozenset({False}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "sinks": frozenset({False}),
            "sliding_window": frozenset({False}),
        },
    )
    def gluon_mha_decode_gfx1250(*args, enable_pdl: bool = False, **kwargs):
        return _decode_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mha_decode_with_kvcache",
        name="gluon_mha_decode_paged_gfx1250",
        solution="gluon",
        # Inside a prefill chunk's extend, the decode rows of a mixed batch
        # split their keys as few ways as the chunk's row blocks allow. MI455X,
        # Muse Spark TP4, FP8, a 512-row chunk over 100k keys with 8-row verify
        # at 110k/200k/450k, a full layer: 3591 us in one extend, 340 with the
        # decode rows here. Sliding layers keep them in the extend: 25 vs 33
        # us of GPU time, and the second launch adds ~140 us of host time.
        features={"rmsnorm_output_gate", "mixed_batch_full_attention_rows"},
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        # Above gluon_mha_decode_gfx1250: runtime lengths and split counts,
        # sliding windows and causal verify rows, and faster at every length
        # measured.
        priority=Priority.SPECIALIZED + 1,
        traits={
            "head_dim": frozenset({64, 128}),
            "page_size": frozenset({64}),
            "window_sink": frozenset({False}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "sinks": frozenset({False}),
            "sliding_window": frozenset({False, True}),
        },
    )
    def gluon_mha_decode_paged_gfx1250(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        max_seqlen_k: int,
        max_seqlen_q: int,
        window_left: int,
        logit_cap: float,
        sinks: torch.Tensor | None,
        return_lse: bool,
        softmax_scale: float | None,
        q_scale: torch.Tensor | None,
        k_scale: torch.Tensor | None,
        v_scale: torch.Tensor | None,
        enable_pdl: bool = False,
        output_gate: torch.Tensor | None = None,
        output_gate_eps: float | None = None,
    ) -> torch.Tensor:
        del enable_pdl  # no programmatic dependent launch on AMD
        if logit_cap != 0.0 or sinks is not None or return_lse:
            raise ValueError(
                "gluon_mha_decode_paged_gfx1250 takes no logit cap, sinks or LSE"
            )
        if q_scale is not None or k_scale is not None or v_scale is not None:
            raise ValueError(
                "gluon_mha_decode_paged_gfx1250 takes unit-scale FP8, not block "
                "scales"
            )
        counters = zeroed_state(
            _decode_paged_num_counters(
                cache_seqlens.shape[0], max_seqlen_q, q.shape[1], k_cache.shape[2]
            ),
            dtype=torch.int32,
            device=q.device,
        )
        output = _decode_paged_gfx1250_impl(
            q,
            k_cache,
            v_cache,
            page_table,
            cache_seqlens,
            max_seqlen_k,
            max_seqlen_q,
            window_left,
            softmax_scale,
            output_gate,
            output_gate_eps,
            counters=counters,
        )
        if is_warming_up():
            # The split count, and with it the reduce variant, follows the
            # batch's cached keys: compile every one at startup.
            _warm_decode_paged_reduce_impl(output, output_gate, output_gate_eps)
        return output

    @register_kernel(
        "attention",
        "mha_extend_with_kvcache",
        name="gluon_mha_extend_paged_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        # Above triton_mha_extend_with_kvcache: 3.3-12x faster at Muse Spark
        # TP4 extends on MI455X.
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({64, 128}),
            "page_size": frozenset({64}),
            "is_causal": frozenset({True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "sinks": frozenset({False}),
            "sliding_window": frozenset({False, True}),
        },
    )
    def gluon_mha_extend_paged_gfx1250(
        q: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        is_causal: bool,
        window_left: int,
        logit_cap: float,
        sinks: torch.Tensor | None,
        return_lse: bool,
        softmax_scale: float | None,
        q_scale: torch.Tensor | None,
        k_scale: torch.Tensor | None,
        v_scale: torch.Tensor | None,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        # cache_seqlens bounds each request's keys; the KV offsets are unread.
        del cu_seqlens_kv, enable_pdl
        if not is_causal or logit_cap != 0.0 or sinks is not None or return_lse:
            raise ValueError(
                "gluon_mha_extend_paged_gfx1250 is causal and takes no logit cap, "
                "sinks or LSE"
            )
        if q_scale is not None or k_scale is not None or v_scale is not None:
            raise ValueError(
                "gluon_mha_extend_paged_gfx1250 takes unit-scale FP8, not block "
                "scales"
            )
        if is_warming_up():
            # Startup's extends have no cached prefix, so they never split.
            _warm_extend_paged_gfx1250_impl(
                q,
                cu_seqlens_q,
                k_cache,
                v_cache,
                page_table,
                cache_seqlens,
                max_seqlen_q,
                window_left,
                softmax_scale,
            )
        return _extend_paged_gfx1250_impl(
            q,
            cu_seqlens_q,
            k_cache,
            v_cache,
            page_table,
            cache_seqlens,
            max_seqlen_q,
            max_seqlen_k,
            window_left,
            softmax_scale,
        )

    @register_kernel(
        "attention",
        "mha_prefill",
        name="gluon_mha_prefill_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k", "v"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({64, 128}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sinks": frozenset({False, True}),
            "skip_softmax": frozenset({False, True}),
            "sliding_window": frozenset({False, True}),
        },
    )
    def gluon_mha_prefill_gfx950(*args, **kwargs):
        return _prefill_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mha_prefill",
        name="gluon_mha_prefill_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k", "v"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({64, 128}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sinks": frozenset({False, True}),
            "skip_softmax": frozenset({False}),
            "sliding_window": frozenset({False, True}),
        },
    )
    def gluon_mha_prefill_gfx1250(*args, **kwargs):
        return _prefill_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mha_extend_with_kvcache",
        name="gluon_mha_extend_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({64, 128, 256}),
            "page_size": frozenset({64}),
            "is_causal": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sinks": frozenset({False, True}),
            "sliding_window": frozenset({False, True}),
        },
    )
    def gluon_mha_extend_gfx950(*args, enable_pdl: bool = False, **kwargs):
        if is_warming_up():
            # The tile, pipeline depth and grid follow the batch; compile
            # every choice at startup rather than on a later request's forward.
            _extend_warmup_impl(*args, **kwargs)
        return _extend_impl(*args, **kwargs)
