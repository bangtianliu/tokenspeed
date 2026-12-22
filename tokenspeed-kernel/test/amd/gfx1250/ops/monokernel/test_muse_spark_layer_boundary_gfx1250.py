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

"""The Muse Spark layer monokernel through the kernel boundary on gfx1250
TP4 (``prepare_muse_spark_layer`` / ``muse_spark_layer_decode``): packed
from the regular path's tensors, a launch equals the direct launch of the
layer kernel bit for bit, and whole residual rows equal every rank's owned
columns. The layer's numerics are test_muse_spark_layer_gfx1250's."""

from __future__ import annotations

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

import muse_spark_reference as ref  # noqa: E402
import test_muse_spark_layer_gfx1250 as layer_test  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.model.muse_spark.monokernel import (  # noqa: E402
    muse_spark_layer_decode,
    muse_spark_layer_rows_supported,
    muse_spark_stuck_record,
    prepare_muse_spark_layer,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4.weight_preprocess import (  # noqa: E402
    _swizzle_mxfp4,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import (  # noqa: E402
    attention,
    dims,
    layer,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.launch import (  # noqa: E402
    proj_words,
)

WORLD, HIDDEN, PAGE = 4, 8192, 64
# The regular gfx1250 MXFP4 MoE whose prepared experts the kernel reads.
EXPERTS_KERNEL = "gluon_mxfp4_gfx1250_precomputed_moe_apply"


def _all_experts(t: torch.Tensor) -> torch.Tensor:
    """``t``'s experts followed by zero experts up to the model's 256: the
    shared bias routes only to the first ``layer_test.EXPERTS``, so the
    kernel never reads the rest, but the packer takes the whole layer."""
    whole = t.new_zeros(256, *t.shape[1:])
    whole[: t.shape[0]] = t
    return whole


def _regular_tensors(me: int, full: bool, sh: dict, dev) -> dict:
    """Rank ``me``'s layer as the regular path holds it: its own QKVG rows
    and o_proj, the replicated pooler and post-expert projections, the
    canonical FP32 ``[8192, 256]`` router, every gain and coefficient whole,
    and the experts as the gluon MoE prepared them."""
    pages = sh["pages"]
    w = layer_test._rank_weights(me, pages, torch.bfloat16, WORLD)
    ranks = [
        layer_test._rank_weights(r, pages, torch.bfloat16, WORLD) for r in range(WORLD)
    ]
    w13, s13, w2, s2 = (t.to(dev) for t in layer_test._raw_experts(me, WORLD))
    return {
        "world": WORLD,
        "rank": me,
        "full": full,
        "qkvg": w["w_qkvg"].to(dev),
        "o": w["w_o"].to(dev),
        "alpha1": sh["alpha1"].to(dev),
        "beta1": sh["beta1"].to(dev),
        "pre_gain": sh["pre_gain"].to(dev),
        "router": sh["router"].t().contiguous().to(dev),
        "router_bias": sh["bias"].to(dev),
        "pool": torch.cat([r["w_pool"] for r in ranks]).to(dev),
        "pool_post_layout": "replicated",
        "experts": tuple(
            _all_experts(t)
            for t in (*_swizzle_mxfp4(w13, s13), *_swizzle_mxfp4(w2, s2))
        ),
        "experts_kernel": EXPERTS_KERNEL,
        "pre_exp_gain": sh["pre_exp_gain"].to(dev),
        "pen_gain": sh["pen_gain"].to(dev),
        "post": torch.cat([r["w_post"] for r in ranks]).to(dev),
        "post_gain": sh["post_gain"].to(dev),
        "alpha2": sh["alpha2"].to(dev),
        "beta2": sh["beta2"].to(dev),
        "in_gain": sh["in_gain"].to(dev),
    }


def _step_operands(me: int, sh: dict, length: int, rows: int, chain: int, dev) -> dict:
    """Rank ``me``'s operands of one step of ``rows // chain`` requests;
    every request shares the test's page table."""
    requests = rows // chain
    end = length + rows - 1
    cs = ref.rope_rows(0, end + 1).to(dev)
    w = layer_test._rank_weights(me, sh["pages"], torch.bfloat16, WORLD)
    k_cache, v_cache = w["k_cache"].to(dev), w["v_cache"].to(dev)
    positions = torch.arange(length - 1, end)
    slots = sh["table"][positions // PAGE].long() * PAGE + positions % PAGE
    table = sh["table"][None].expand(requests, -1).contiguous().to(dev)
    # Row t of request b sits at the test's position of row t.
    seq_len = (positions + 1).to(torch.int32).view(requests, chain).to(dev)
    if requests > 1:
        seq_len = seq_len[:1].expand(requests, -1)
        slots = slots[:chain].repeat(requests)
    return dict(
        h=sh["h"].contiguous().to(dev),
        a=sh["a_in"].to(dev),
        seq_len=seq_len.reshape(-1).contiguous(),
        slot=slots.to(torch.int32).to(dev),
        page_table=table,
        k_cache=k_cache,
        v_cache=v_cache,
        cos_sin=cs,
    )


def _worker(me: int, port: int, full: bool, rows: int, chain: int) -> None:
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=me,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{me}")
        ctx = get_or_create_context(heap_size=512 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, me, dev)
        length = 3000
        sh = layer_test._shared(0, length, rows)
        prepared = prepare_muse_spark_layer(
            tensors=_regular_tensors(me, full, sh, dev), max_rows=max(rows, 8)
        )
        assert prepared.features == frozenset(
            {
                "whole_rows",
                "whole_residual",
                "draft_tap",
                "projection_hand_off",
                "tree_mask",
                "bf16_experts",
            }
        )
        assert prepared.proj_words == proj_words(WORLD)
        scratch = ctx.zeros((prepared.scratch_pairs,), dtype=torch.int64)
        group.finish_prepare()

        operands = _step_operands(me, sh, length, rows, chain, dev)
        cs = operands["cos_sin"]
        step = torch.full((1,), 5, dtype=torch.int32, device=dev)
        # Serving's stuck-poll record, pinned memory: a launch that runs
        # through leaves it empty.
        record = muse_spark_stuck_record(
            grid=layer.GRID, waves=layer.WAVES, path=None, scratch=scratch, rank=me
        )

        def boundary_launch(layer_index: int, whole_rows: bool):
            h_out = torch.empty(rows, HIDDEN, device=dev)
            a_out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
            # Compile on every rank before any rank launches.
            for compile_only in (True, False):
                muse_spark_layer_decode(
                    prepared,
                    # The regular model holds no rotary table for a NoPE
                    # layer; the direct launch below passes the real one.
                    **{**operands, "cos_sin": None if full else cs},
                    h_out=h_out,
                    a_out=a_out,
                    scratch=scratch,
                    step=step,
                    peer_bases=group.bases,
                    layer_index=layer_index,
                    chain=chain,
                    whole_rows=whole_rows,
                    tap=None,
                    tap_slot=None,
                    warm_next=None,
                    proj_in=None,
                    proj_out=None,
                    stuck_rec=record.tensor,
                    compile_only=compile_only,
                )
                torch.cuda.synchronize()
                dist.barrier()
            return h_out.cpu(), a_out.cpu()

        # The direct launch, as test_muse_spark_layer_gfx1250 makes it, from
        # the same packed operands.
        weights = prepared.weights
        h_direct = torch.empty(rows, HIDDEN, device=dev)
        a_direct = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
        attn_ops, table_stride, moe_ops, expert_ops = weights.kernel_args(
            **operands, h_out=h_direct, a_out=a_direct
        )
        plan = layer.layer_plan(
            world=WORLD,
            full=full,
            experts_bf16=False,
            rows=rows,
            chain=chain,
            proj_in=False,
            proj_out=False,
        )
        layer.gluon_muse_spark_layer_gfx1250[(plan.grid,)](
            scratch, step, 1, group.bases, attn_ops, table_stride, moe_ops,
            expert_ops, None, None, None, plan.key, me,
            0 if full else layer.WINDOW, not full,
            num_warps=dims.NUM_WARPS, **extern_compile_options(),
        )  # fmt: skip
        torch.cuda.synchronize()
        dist.barrier()

        # The launch keeps whole residual rows on every rank (its
        # whole_residual feature): it has no owned-columns form.
        with pytest.raises(ValueError, match="whole residual rows"):
            boundary_launch(2, whole_rows=False)
        h_whole, a_whole = boundary_launch(2, whole_rows=True)
        assert torch.equal(h_whole, h_direct.cpu())
        assert torch.equal(a_whole, a_direct.cpu())
        parts = [torch.empty_like(h_whole) for _ in range(WORLD)]
        dist.all_gather(parts, h_whole)
        assert all(torch.equal(parts[0], p) for p in parts)
        assert not record.any()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "full, rows, chain",
    [
        (False, 1, 1),
        (True, 1, 1),
        (False, 8, 8),
        (True, 8, 8),
        (True, 8, 4),
        (False, 16, 8),
        (True, 16, 8),
    ],
    ids=[
        "sliding-decode",
        "full-decode",
        "sliding-verify",
        "full-verify",
        "full-two-verifies",
        "sliding-two-8-row-verifies",
        "full-two-8-row-verifies",
    ],
)
def test_a_prepared_layer_launches_as_the_kernel_does(full, rows, chain):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(port, full, rows, chain), nprocs=WORLD, join=True)


def _one_rank_tensors(**override) -> dict:
    dev = torch.device("cuda")
    sh = layer_test._shared(0, 3000, 1)
    tensors = _regular_tensors(0, False, sh, dev)
    tensors.update(override)
    return tensors


def test_the_packer_refuses_a_group_or_experts_the_kernel_does_not_read():
    with pytest.raises(ValueError, match=r"TP group of \(4, 8\), not 2"):
        prepare_muse_spark_layer(tensors=_one_rank_tensors(world=2), max_rows=8)
    with pytest.raises(ValueError, match="gfx1250 gluon MXFP4 layout"):
        prepare_muse_spark_layer(
            tensors=_one_rank_tensors(
                experts_kernel="gluon_mxfp4_a8w4_situ_gfx1250_precomputed_moe_apply"
            ),
            max_rows=8,
        )


def test_a_launch_refuses_warm_next_without_proj_out():
    """The gfx1250 layer warms nothing (it takes the next layer only for
    its projection, proj_out): the decode op raises rather than drop the
    operand."""
    prepared = prepare_muse_spark_layer(tensors=_one_rank_tensors(), max_rows=8)
    with pytest.raises(ValueError, match="does not take warm_next without proj_out"):
        prepared.decode(
            weights=prepared.weights,
            scratch=None,
            step=None,
            peer_bases=None,
            layer_index=1,
            chain=1,
            whole_rows=True,
            tap=None,
            tap_slot=None,
            warm_next=prepared,
            proj_in=None,
            proj_out=None,
            stuck_rec=None,
            compile_only=True,
        )


def test_a_launch_takes_a_draft_tap_of_its_rows_and_refuses_others():
    """A tap is a contiguous BF16 ``[>= rows, slots, 8192]`` buffer with its
    slot: the launch compiles the tap's store for one, and refuses any
    other operand rather than store past it or round into another dtype."""
    dev = torch.device("cuda")
    sh = layer_test._shared(0, 3000, 1)
    prepared = prepare_muse_spark_layer(tensors=_one_rank_tensors(), max_rows=8)
    operands = _step_operands(0, sh, 3000, 1, 1, dev)

    def compile_with(tap, tap_slot):
        muse_spark_layer_decode(
            prepared,
            **operands,
            h_out=torch.empty(1, HIDDEN, device=dev),
            a_out=torch.empty(1, HIDDEN, dtype=torch.bfloat16, device=dev),
            scratch=torch.zeros(prepared.scratch_pairs, dtype=torch.int64, device=dev),
            step=torch.full((1,), 5, dtype=torch.int32, device=dev),
            peer_bases=torch.zeros(WORLD, dtype=torch.int64, device=dev),
            layer_index=2,
            chain=1,
            whole_rows=True,
            tap=tap,
            tap_slot=tap_slot,
            warm_next=None,
            proj_in=None,
            proj_out=None,
            stuck_rec=None,
            compile_only=True,
        )

    def taps(*shape, dtype=torch.bfloat16):
        return torch.zeros(*shape, dtype=dtype, device=dev)

    compile_with(taps(1, 3, HIDDEN), 1)
    # More rows than the launch's (a buffer sized for the largest step).
    compile_with(taps(4, 3, HIDDEN), 2)
    with pytest.raises(ValueError, match="tap and tap_slot come together"):
        compile_with(taps(1, 3, HIDDEN), None)
    with pytest.raises(ValueError, match="tap and tap_slot come together"):
        compile_with(None, 1)
    for tap, tap_slot in (
        (taps(1, 3, HIDDEN, dtype=torch.float32), 1),
        (taps(1, HIDDEN), 0),
        (taps(0, 3, HIDDEN), 1),
        (taps(1, 3, HIDDEN // 2), 1),
        (taps(1, 3, HIDDEN), 3),
        (taps(1, 3, HIDDEN), -1),
        (taps(1, 3, 2 * HIDDEN)[:, :, ::2], 1),
    ):
        with pytest.raises(ValueError, match=r"tap: contiguous BF16 \[>=1, slots"):
            compile_with(tap, tap_slot)


def test_the_layer_serves_two_requests_verifies_and_no_more():
    """The gfx1250 kernel serves launches of up to 16 rows (two requests'
    8-row verifies, concurrency 2); a layer of more rows finds no kernel
    (that step keeps the regular path)."""
    assert muse_spark_layer_rows_supported(8)
    assert muse_spark_layer_rows_supported(16)
    assert not muse_spark_layer_rows_supported(17)
    assert prepare_muse_spark_layer(tensors=_one_rank_tensors(), max_rows=16)
    assert prepare_muse_spark_layer(tensors=_one_rank_tensors(), max_rows=17) is None
