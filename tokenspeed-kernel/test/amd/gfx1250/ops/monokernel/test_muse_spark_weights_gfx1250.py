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
"""The gfx1250 Muse Spark packer reads the pooler and post-expert projections
either replicated (a one-node group) or as the rank's column-parallel rows (a
group across nodes): both pack the same layer. CPU only."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import dims, weights

HIDDEN, POOLED, EXPERTS = weights.HIDDEN, weights.POOLED, weights.EXPERTS


def _bf16(gen: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=gen).to(torch.bfloat16)


def _shared(world: int) -> dict:
    """One world's tensors, the same on every rank except the rank's own
    qkvg and o rows."""
    gen = torch.Generator().manual_seed(world)
    f32 = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    experts = tuple(torch.zeros(EXPERTS, 1, dtype=torch.uint8) for _ in range(4))
    return {
        "world": world,
        "full": False,
        "qkvg": _bf16(gen, dims.qkvg_of(world), HIDDEN),
        "o": _bf16(gen, HIDDEN, dims.q_of(world)),
        "alpha1": f32(HIDDEN),
        "beta1": f32(HIDDEN),
        "pre_gain": f32(HIDDEN),
        "router": f32(HIDDEN, EXPERTS),
        "router_bias": f32(EXPERTS),
        "pool": _bf16(gen, POOLED, HIDDEN),
        "experts": experts,
        "pre_exp_gain": f32(POOLED),
        "pen_gain": f32(POOLED),
        "post": _bf16(gen, HIDDEN, POOLED),
        "post_gain": f32(HIDDEN),
        "alpha2": f32(HIDDEN),
        "beta2": f32(HIDDEN),
        "in_gain": f32(HIDDEN),
    }


def _rank_shard(shared: dict, rank: int) -> dict:
    """The rank's column-parallel rows, as their own contiguous storage (as
    the runtime loads them across nodes)."""
    world = shared["world"]
    pool_rows, owned = dims.pool_rows_of(world), dims.owned_of(world)
    shards = shared["pool"].split(pool_rows)
    ranks = [rank] if world == 4 else [rank, (rank + 4) % 8]
    return {
        **shared,
        "pool": torch.cat([shards[r] for r in ranks]),
        "post": shared["post"][rank * owned : (rank + 1) * owned].clone(),
    }


def _same_bytes(a: object, b: object) -> bool:
    if isinstance(a, tuple):
        return len(a) == len(b) and all(map(_same_bytes, a, b))
    if not isinstance(a, torch.Tensor):
        return a == b
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


@pytest.mark.parametrize("world", dims.WORLDS)
def test_a_rank_shard_packs_the_bytes_the_replicated_layer_packs(world):
    shared = _shared(world)
    for rank in range(world):
        replicated = weights.pack_layer(
            **shared, rank=rank, pool_post_layout="replicated"
        )
        sharded = weights.pack_layer(
            **_rank_shard(shared, rank), rank=rank, pool_post_layout="rank_shard"
        )
        for field in dataclasses.fields(weights.LayerWeights):
            mine = getattr(replicated, field.name)
            theirs = getattr(sharded, field.name)
            assert _same_bytes(mine, theirs), f"rank {rank} of {world}: {field.name}"
        assert sharded.pool.is_contiguous() and sharded.post.is_contiguous()
        assert torch.equal(
            sharded.pool[: POOLED // world], shared["pool"].chunk(world)[rank]
        )
        if world == 8:
            assert torch.equal(
                sharded.pool[512:], shared["pool"].chunk(world)[rank ^ 4]
            )
        assert torch.equal(sharded.router, shared["router"].chunk(world)[rank].t())
        assert torch.equal(sharded.post, shared["post"].chunk(world)[rank])


def test_the_packer_refuses_a_layout_that_does_not_match_the_shapes():
    shared = _shared(8)
    with pytest.raises(ValueError, match=r"pool: expected .*\(1024, 8192\)"):
        weights.pack_layer(**shared, rank=0, pool_post_layout="rank_shard")
    narrow = _rank_shard(shared, 0)
    narrow["pool"] = narrow["pool"][:512]
    with pytest.raises(ValueError, match=r"pool: expected .*\(1024, 8192\)"):
        weights.pack_layer(**narrow, rank=0, pool_post_layout="rank_shard")
    with pytest.raises(ValueError, match=r"post: expected .*\(8192, 4096\)"):
        weights.pack_layer(
            **_rank_shard(shared, 0), rank=0, pool_post_layout="replicated"
        )
    with pytest.raises(ValueError, match="pool_post_layout: expected one of"):
        weights.pack_layer(**shared, rank=0, pool_post_layout="sharded")


def _bf16_experts(world: int, inter: int | None = None) -> tuple[torch.Tensor, ...]:
    """BF16 experts as the regular BF16 MoE holds them, on the meta device
    (a TP4 w13 is 4 GiB): ``[E, 2 inter, 4096]`` and ``[E, 4096, inter]``."""
    inter = dims.inter_of(world) if inter is None else inter
    meta = dict(dtype=torch.bfloat16, device="meta")
    return (
        torch.empty(EXPERTS, 2 * inter, POOLED, **meta),
        torch.empty(EXPERTS, POOLED, inter, **meta),
    )


@pytest.mark.parametrize("world", dims.WORLDS)
def test_bf16_experts_pack_in_place_and_pass_their_expert_strides(world):
    w13, w2 = _bf16_experts(world)
    shared = {**_shared(world), "experts": (w13, w2)}
    packed = weights.pack_layer(**shared, rank=0, pool_post_layout="replicated")
    assert packed.experts_bf16
    assert packed.w13 is w13 and packed.w2 is w2
    t = torch.empty(0)
    names = ("h", "a", "seq_len", "slot", "page_table", "k_cache", "v_cache")
    names += ("cos_sin", "h_out", "a_out")
    *_, expert_ops = packed.kernel_args(**{n: t for n in names})
    assert len(expert_ops) == 4
    assert expert_ops[0] is w13 and expert_ops[1] is w2
    assert expert_ops[2:] == (
        2 * dims.inter_of(world) * POOLED,
        POOLED * dims.inter_of(world),
    )
    mx = weights.pack_layer(**_shared(world), rank=0, pool_post_layout="replicated")
    assert not mx.experts_bf16


def test_the_packer_refuses_bf16_experts_of_another_rank_width():
    w13, w2 = _bf16_experts(8, inter=1024)  # TP4's width at TP8
    with pytest.raises(ValueError, match=r"w13: expected .*\(256, 1024, 4096\)"):
        weights.pack_layer(
            **{**_shared(8), "experts": (w13, w2)},
            rank=0,
            pool_post_layout="replicated",
        )


@pytest.mark.parametrize("world", dims.WORLDS)
@pytest.mark.parametrize("rows", [1, 8, 16])
def test_a_bf16_experts_plan_shares_the_mxfp4_plans_scratch(world, rows):
    """Consecutive launches of either experts' layers share one scratch:
    the BF16 plan lays out the same regions (its stages use the MXFP4
    experts' p1 and xqf) and reads its rows from p1."""
    from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import layer

    kw = dict(
        world=world, full=False, rows=rows, chain=rows, proj_in=False, proj_out=False
    )
    mx = layer.layer_plan(experts_bf16=False, **kw)
    bf = layer.layer_plan(experts_bf16=True, **kw)
    assert bf.regions == mx.regions and bf.scratch_pairs == mx.scratch_pairs
    assert "p1" in bf.stage("ex1").reads and "xq" in mx.stage("ex1").reads
