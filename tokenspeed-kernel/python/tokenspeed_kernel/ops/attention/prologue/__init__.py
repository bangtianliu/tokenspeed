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

"""Attention prologue: everything between the QKV projections and core attention.

A prologue takes a layer's projected query and key/value rows and leaves the
query ready for the attention kernel and the key/value rows in the KV cache:
optional per-head QK RMSNorm, optional rotary embedding (plain or multimodal),
KV quantization for the cache format, and the KV cache write. Models describe
the steps once; which kernels run them is a dispatch decision made here, so a
fused kernel covering several steps can replace the step-by-step path without
any model knowing.

Two layouts share one vocabulary:

* :func:`gqa_prologue` -- grouped-query (and multi-head) attention
  with separate K and V cache planes.
* :func:`mla_prologue` -- multi-head latent attention with one
  latent-plus-RoPE cache plane.

docs/design/attention-prologue.md states the numerics contract. Inputs may be
overwritten.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from tokenspeed_kernel.ops.attention.prologue.checks import (
    check_gqa_request,
    check_latent_store,
    check_mla_request,
)
from tokenspeed_kernel.ops.attention.prologue.types import (
    ConvBatch,
    ConvStream,
    FP8TensorScales,
    GQAPrologueOutput,
    HeadKVCache,
    HeadNorm,
    KVCacheFormat,
    KVShortConv,
    LatentKVCache,
    MLAExpandedKV,
    MLAPrologueOutput,
    MRope,
    MXFP8Scales,
    PackedMXFP8Rows,
    PerTokenHeadPlanes,
    ProjectedQKV,
    RelativeHeadNorm,
    RopeStyle,
    Rotary,
    packed_mxfp8_row_bytes,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.profiling import ShapeCapture, kernel_scope
from tokenspeed_kernel.registry import KernelRegistry
from tokenspeed_kernel.selection import (
    SelectedKernel,
    select_kernel,
    spec_matches_shape_traits,
    spec_matches_traits,
)
from tokenspeed_kernel.signature import dense_tensor_format, format_signature


@lru_cache(maxsize=4096)
def _select(
    mode: str,
    dtype: torch.dtype,
    traits: tuple[tuple[str, object], ...],
    features: frozenset[str],
    solution: str | None,
    override: str | None,
) -> SelectedKernel:
    """Select the kernel for a request, once per distinct request; an override
    may name only a kernel this platform runs whose traits cover the request,
    since solutions drop inputs their traits exclude."""
    role = {"gqa_prologue": "q", "projected_gqa_prologue": "hidden"}.get(mode, "query")
    kernel = select_kernel(
        "attention",
        mode,
        format_signature(**{role: dense_tensor_format(dtype)}),
        features=features,
        traits=dict(traits),
        solution=solution,
        override=override,
    )
    spec = KernelRegistry.get().get_by_name(kernel.name)
    if not (
        (spec.family, spec.mode) == ("attention", mode)
        and spec.capability.satisfied_by(current_platform())
        and spec_matches_traits(spec, dict(traits))
        and spec_matches_shape_traits(spec, dict(traits))
    ):
        raise ValueError(
            f"{kernel.name} does not serve attention.{mode} with {dict(traits)}"
        )
    return kernel


def _kv_conv_trait(norm: HeadNorm | RelativeHeadNorm | None) -> str:
    """Whether the K/V rows take a short convolution, over decode or extend
    batches (whose pre-chunk taps read the ring or the checkpoint)."""
    if not isinstance(norm, RelativeHeadNorm) or norm.kv_conv is None:
        return "none"
    return "extend" if norm.kv_conv.batch.num_extends else "decode"


def _gqa_traits(
    num_tokens: int,
    num_q_heads: int,
    dtype: torch.dtype,
    norm: HeadNorm | RelativeHeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
    return_kv: bool,
) -> tuple[dict[str, object], frozenset[str]]:
    """The selection traits and required features of a GQA prologue request."""
    head_dim = cache.k_cache.shape[-1]
    traits = {
        "head_dim": head_dim,
        "token_heads": num_tokens * num_q_heads,
        "has_norm": isinstance(norm, HeadNorm),
        "relative_norm": isinstance(norm, RelativeHeadNorm),
        "kv_conv": _kv_conv_trait(norm),
        "kv_format": cache.format.value,
        "kv_convert": cache.format is KVCacheFormat.NATIVE
        and cache.k_cache.dtype is not dtype,
        "mrope": rotary is not None and rotary.positions.ndim == 2,
        "partial_rotary": rotary is not None and rotary.rotary_dim != head_dim,
        "return_kv": return_kv,
        "rope_style": "none" if rotary is None else rotary.style.value,
    }
    features = (
        frozenset({"materialized_qk_norm"})
        if isinstance(norm, HeadNorm) and norm.round_before_rope
        else frozenset()
    )
    return traits, features


def gqa_prologue(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    norm: HeadNorm | RelativeHeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
    query_dtype: torch.dtype,
    return_kv: bool,
    solution: str | None,
    override: str | None,
) -> GQAPrologueOutput:
    """Prepare one GQA layer's query and write its key/value rows to the cache.

    Head counts and widths are read from ``cache``.

    Args:
        q: Query ``[num_tokens, num_q_heads * head_dim]``, or ``[num_tokens,
            num_q_heads, head_dim]``; rows and heads may be strided (a view of
            the packed QKV projection) but each head is contiguous.
        k: Key ``[num_tokens, num_kv_heads * head_dim]``.
        v: Value ``[num_tokens, num_kv_heads * head_dim]``.
        norm: Per-head RMSNorm, relative attention's head steps (which also
            return the relative logits, and with a K/V convolution take its
            inputs as ``k`` and ``v``), or ``None``.
        rotary: Rotary embedding, or ``None`` for NoPE.
        cache: KV cache destination.
        query_dtype: Dtype of the returned query: ``q``'s dtype, or an FP8
            dtype for an attention kernel that reads FP8 queries at unit
            scale, so the prologue's store converts it instead of a separate
            cast.
        return_kv: Also return the rotated key and the value rows, for
            attention kernels that read them instead of the cache.
        solution: Optional registered solution to select.
        override: Optional exact kernel name; it must serve the request.

    Returns:
        The query in ``query_dtype`` and optional key/value rows, in ``k``'s
        dtype, for core attention.
    """
    check_gqa_request(q, k, v, norm, rotary, cache)
    if query_dtype not in (q.dtype, torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError(
            f"gqa_prologue returns the query in q's dtype {q.dtype} or FP8, "
            f"not {query_dtype}"
        )
    num_tokens = q.shape[0]
    num_kv_heads, head_dim = cache.k_cache.shape[-2:]
    num_q_heads = q.shape[1:].numel() // head_dim
    traits, features = _gqa_traits(
        num_tokens, num_q_heads, q.dtype, norm, rotary, cache, return_kv
    )
    kernel = _select(
        "gqa_prologue", q.dtype, tuple(traits.items()), features, solution, override
    )
    shape_params = {
        "num_tokens": num_tokens,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
    }
    ShapeCapture.get().record(
        "attention", "gqa_prologue", kernel.name, q.dtype, shape_params
    )
    with kernel_scope(
        "attention", "gqa_prologue", q.dtype, kernel_name=kernel.name, **shape_params
    ):
        return kernel(
            q=q,
            k=k,
            v=v,
            norm=norm,
            rotary=rotary,
            cache=cache,
            query_dtype=query_dtype,
            return_kv=return_kv,
            enable_pdl=pdl_enabled(),
        )


def projected_gqa_prologue(
    projection: ProjectedQKV,
    *,
    norm: HeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
    query_dtype: torch.dtype,
    return_kv: bool,
    solution: str | None,
    override: str | None,
) -> GQAPrologueOutput:
    """Project one GQA layer's packed QKV rows, then run :func:`gqa_prologue` on them.

    The composite runs ``projection.project`` and then :func:`gqa_prologue`;
    a fused solution, which runs the product itself, serves only a
    ``plain_mm`` projection, with the GEMM kernel ``gemm.mm`` selects for it,
    and gives the composite's bytes.

    Args:
        projection: The activations, the packed weight and the layer's projection.
        norm: Per-head RMSNorm, or ``None``.
        rotary: Rotary embedding, or ``None`` for NoPE.
        cache: KV cache destination; head counts and widths are read from it.
        query_dtype: As for :func:`gqa_prologue`.
        return_kv: As for :func:`gqa_prologue`.
        solution: Optional registered solution to select.
        override: Optional exact kernel name; it must serve the request.

    Returns:
        As :func:`gqa_prologue` returns.
    """
    kernel = _select_projected(
        projection, norm, rotary, cache, query_dtype, return_kv, solution, override
    )
    hidden, weight = projection.hidden, projection.weight
    num_kv_heads, head_dim = cache.k_cache.shape[-2:]
    num_tokens, hidden_size = hidden.shape
    num_q_rows = weight.shape[0] - 2 * num_kv_heads * head_dim
    shape_params = {
        "num_tokens": num_tokens,
        "hidden_size": hidden_size,
        "num_q_heads": num_q_rows // head_dim,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
    }
    ShapeCapture.get().record(
        "attention", "projected_gqa_prologue", kernel.name, hidden.dtype, shape_params
    )
    with kernel_scope(
        "attention",
        "projected_gqa_prologue",
        hidden.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            projection=projection,
            norm=norm,
            rotary=rotary,
            cache=cache,
            query_dtype=query_dtype,
            return_kv=return_kv,
            enable_pdl=pdl_enabled(),
        )


def _select_projected(
    projection: ProjectedQKV,
    norm: HeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
    query_dtype: torch.dtype,
    return_kv: bool,
    solution: str | None,
    override: str | None,
) -> SelectedKernel:
    hidden, weight = projection.hidden, projection.weight
    num_kv_heads, head_dim = cache.k_cache.shape[-2:]
    if hidden.ndim != 2 or weight.ndim != 2 or weight.shape[1] != hidden.shape[1]:
        raise ValueError(
            f"hidden {tuple(hidden.shape)} and weight {tuple(weight.shape)} are "
            "not [num_tokens, K] and [N, K]"
        )
    num_q_rows = weight.shape[0] - 2 * num_kv_heads * head_dim
    if num_q_rows <= 0 or num_q_rows % head_dim:
        raise ValueError(
            f"a {weight.shape[0]}-row weight is not query heads plus "
            f"{num_kv_heads} key and value heads of {head_dim}"
        )
    num_tokens, hidden_size = hidden.shape
    traits, features = _gqa_traits(
        num_tokens,
        num_q_rows // head_dim,
        hidden.dtype,
        norm,
        rotary,
        cache,
        return_kv,
    )
    traits = {
        "m": num_tokens,
        "n": weight.shape[0],
        "k": hidden_size,
        **traits,
        "cos_sin_fp32": rotary is not None
        and rotary.cos_sin_cache.dtype == torch.float32,
        "norm_offset": None if norm is None else float(norm.weight_offset),
        "plain_mm_kernel": _plain_mm_kernel(projection),
        "query_convert": query_dtype != hidden.dtype,
    }
    kernel = _select(
        "projected_gqa_prologue",
        hidden.dtype,
        tuple(traits.items()),
        features,
        solution,
        override,
    )
    return kernel


def projected_gqa_prologue_kernel(
    projection: ProjectedQKV,
    *,
    norm: HeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
    query_dtype: torch.dtype,
    return_kv: bool,
    solution: str | None,
    override: str | None,
) -> str:
    """Name of the kernel :func:`projected_gqa_prologue` selects for these
    arguments, which it takes as that function does."""
    return _select_projected(
        projection, norm, rotary, cache, query_dtype, return_kv, solution, override
    ).name


def _plain_mm_kernel(projection: ProjectedQKV) -> str:
    """The kernel ``gemm.mm`` runs a ``plain_mm`` projection on, which a fused
    solution must match; "none" for any other projection."""
    from tokenspeed_kernel.ops.gemm import mm_kernel_name

    if not projection.plain_mm:
        return "none"
    name = mm_kernel_name(projection.hidden, projection.weight)
    return "none" if name is None else name


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    head_dim: int,
    norm: HeadNorm | None,
    rotary: Rotary | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize and rotate query and key heads without writing a cache.

    For keys that are not attention K/V, such as a sparse-attention indexer's;
    the GQA prologue's kernels and numerics, with no cache rows to write.

    Args:
        q: Query ``[num_tokens, q_heads * head_dim]``.
        k: Key ``[num_tokens, k_heads * head_dim]``.
        head_dim: Width of one head.
        norm: Per-head RMSNorm, or ``None``.
        rotary: Rotary embedding, or ``None`` for NoPE.

    Returns:
        The query and key, each ``[num_tokens, heads * head_dim]``.
    """
    no_rows = k.new_empty(0, k.shape[1:].numel() // head_dim, head_dim)
    out = gqa_prologue(
        q,
        k,
        k,
        norm=norm,
        rotary=rotary,
        cache=HeadKVCache(
            k_cache=no_rows,
            v_cache=no_rows,
            scales=None,
            slots=k.new_empty(0, dtype=torch.int64),
        ),
        query_dtype=q.dtype,
        return_kv=True,
        solution=None,
        override=None,
    )
    return out.q, out.k


def _select_mla(
    query_dtype: torch.dtype,
    num_tokens: int,
    num_heads: int,
    *,
    expanded: MLAExpandedKV | None,
    rotary: Rotary | None,
    cache: LatentKVCache | None,
    solution: str | None,
    override: str | None,
) -> SelectedKernel:
    if cache is None:
        # No destination: the cache-derived traits take the native full-write
        # values and ``store`` selects the solutions that return the latent.
        traits = {
            "token_heads": num_tokens * num_heads,
            "expanded": False,
            "full_write": True,
            "kv_format": KVCacheFormat.NATIVE.value,
            "kv_convert": False,
            "rope_style": "none" if rotary is None else rotary.style.value,
            "sanitize": False,
            "store": False,
        }
    else:
        traits = {
            "token_heads": num_tokens * num_heads,
            "expanded": expanded is not None,
            "full_write": cache.slots.numel() == num_tokens,
            "kv_format": cache.format.value,
            "kv_convert": cache.format is KVCacheFormat.NATIVE
            and cache.kv_cache.dtype is not query_dtype,
            "rope_style": "none" if rotary is None else rotary.style.value,
            "sanitize": cache.sanitize,
            "store": True,
        }
    return _select(
        "mla_prologue",
        query_dtype,
        tuple(traits.items()),
        frozenset(),
        solution,
        override,
    )


def mla_prologue_kernel(
    query_dtype: torch.dtype,
    num_tokens: int,
    num_heads: int,
    *,
    expanded: MLAExpandedKV | None,
    rotary: Rotary | None,
    cache: LatentKVCache | None,
    solution: str | None,
    override: str | None,
) -> str:
    """Name of the kernel :func:`mla_prologue` selects for ``num_tokens`` rows
    of ``num_heads`` query heads in ``query_dtype`` and the other arguments as
    :func:`mla_prologue` takes them, for a caller that fuses its work into
    another launch only where one solution would run."""
    return _select_mla(
        query_dtype,
        num_tokens,
        num_heads,
        expanded=expanded,
        rotary=rotary,
        cache=cache,
        solution=solution,
        override=override,
    ).name


def mla_prologue(
    query: torch.Tensor,
    q_pe: torch.Tensor,
    latent_cache: torch.Tensor,
    *,
    expanded: MLAExpandedKV | None,
    rotary: Rotary | None,
    cache: LatentKVCache | None,
    solution: str | None,
    override: str | None,
) -> MLAPrologueOutput:
    """Prepare one MLA layer's attention inputs and write its latent rows.

    Args:
        query: ``[num_tokens, num_heads, q_nope_dim + rope_dim]`` buffer whose
            leading channels already hold the query's non-RoPE part: the
            absorbed latent query (``q_nope_dim == kv_lora_rank``) or a
            per-head query that attends expanded keys. For absorbed attention
            with a non-FP8 cache (not planes) its RoPE channels receive the
            rotated ``q_pe``; otherwise the returned query is a fresh tensor.
        q_pe: Unrotated query RoPE part ``[num_tokens, num_heads, rope_dim]``;
            it may alias ``query``'s RoPE channels.
        latent_cache: ``[num_tokens, kv_lora_rank + rope_dim]`` normalized
            latent followed by the unrotated key RoPE part; absorbed attention
            may rotate it in place.
        expanded: Per-head keys and values when attention does not absorb
            the latent up-projection; ``None`` for absorbed attention, which
            reads the latent cache. Expanded attention returns fresh tensors
            and leaves every input as given, so a graph segment can run it
            ahead of a break that still reads them.
        rotary: Rotary embedding, or ``None`` for NoPE.
        cache: Latent cache destination, or ``None`` to rotate without
            storing: absorbed attention only, the rotated latent rows come
            back as ``latent`` for :func:`latent_store`, so a caller can gather
            rows from other ranks between the rotation and the store (query
            context parallelism) and still write the bytes the fused path
            writes.
        solution: Optional registered solution to select.
        override: Optional exact kernel name; it must serve the request.

    Returns:
        The query, plus the per-head keys and values of expanded attention:
        FP8 e4m3 for an FP8 cache (not per-token-head planes), else in the query dtype.
    """
    check_mla_request(query, q_pe, latent_cache, expanded, rotary, cache)
    num_tokens, num_heads, width = query.shape
    rope_dim = q_pe.shape[-1]
    kv_lora_rank = latent_cache.shape[-1] - rope_dim
    kernel = _select_mla(
        query.dtype,
        num_tokens,
        num_heads,
        expanded=expanded,
        rotary=rotary,
        cache=cache,
        solution=solution,
        override=override,
    )
    shape_params = {
        "num_tokens": num_tokens,
        "num_heads": num_heads,
        "q_nope_dim": width - rope_dim,
        "kv_lora_rank": kv_lora_rank,
        "qk_rope_head_dim": rope_dim,
    }
    ShapeCapture.get().record(
        "attention", "mla_prologue", kernel.name, query.dtype, shape_params
    )
    with kernel_scope(
        "attention",
        "mla_prologue",
        query.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            query=query,
            q_pe=q_pe,
            latent_cache=latent_cache,
            expanded=expanded,
            rotary=rotary,
            cache=cache,
            enable_pdl=pdl_enabled(),
        )


def latent_store(
    latent: torch.Tensor,
    *,
    kv_lora_rank: int,
    cache: LatentKVCache,
) -> None:
    """Store rotated latent rows into a native or packed MXFP8 latent cache.

    The store step of :func:`mla_prologue` on its own, for rows the prologue
    rotated without a cache (``cache=None``): the leading
    ``cache.slots.numel()`` rows of ``latent`` land at ``cache.slots``, rows
    whose ``write_mask`` entry is False are skipped. Writes the bytes the
    fused prologue writes for a native cache, since both round the rotation
    once.

    Args:
        latent: ``[num_tokens, kv_lora_rank + rope_dim]`` rotated latent rows
            in the activation dtype (``MLAPrologueOutput.latent``, possibly
            gathered across ranks since).
        kv_lora_rank: Width of the latent part; the rest of a row is RoPE.
        cache: Native or packed MXFP8 destination with its slots and write mask.
    """
    from tokenspeed_kernel.ops.attention.prologue.composite import (
        composite_latent_store,
    )

    check_latent_store(latent, cache)
    if not 0 < kv_lora_rank < latent.shape[-1]:
        raise ValueError(
            f"kv_lora_rank {kv_lora_rank} must split a {latent.shape[-1]}-wide row"
        )
    composite_latent_store(
        latent, kv_lora_rank=kv_lora_rank, cache=cache, enable_pdl=pdl_enabled()
    )


__all__ = [
    "ConvBatch",
    "ConvStream",
    "FP8TensorScales",
    "GQAPrologueOutput",
    "HeadKVCache",
    "HeadNorm",
    "KVCacheFormat",
    "KVShortConv",
    "LatentKVCache",
    "MLAExpandedKV",
    "MLAPrologueOutput",
    "MRope",
    "MXFP8Scales",
    "PackedMXFP8Rows",
    "packed_mxfp8_row_bytes",
    "PerTokenHeadPlanes",
    "ProjectedQKV",
    "RelativeHeadNorm",
    "RopeStyle",
    "Rotary",
    "gqa_prologue",
    "latent_store",
    "mla_prologue",
    "mla_prologue_kernel",
    "projected_gqa_prologue",
    "qk_norm_rope",
]


# Backend registration (side-effect imports)
import tokenspeed_kernel.ops.attention.prologue.composite  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.prologue.gluon  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.prologue.triton  # noqa: E402,F401
