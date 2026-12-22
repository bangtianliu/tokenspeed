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

"""Check that only the pre-expert projection stores both TP8 shards."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import dims, weights


def test_w8_node_local_loader_and_packer():
    # Platform detection during model imports and the global workspace cache
    # must stay isolated from unrelated tests in the same pytest worker.
    subprocess.run([sys.executable, __file__], check=True)


def _load_projection(ms, mapping, checkpoint, name):
    from tokenspeed.runtime.model_loader.weight_utils import (
        initialize_dummy_integer_weights,
        initialize_dummy_weights,
    )

    output_size, input_size = checkpoint.shape
    rank = mapping.rank
    rows = output_size // mapping.world_size
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with (
            patch.dict(ms.global_server_args_dict, mapping=mapping),
            patch.object(ms.KimiK3LatentDownOp, "initialize", return_value=None),
            patch.object(
                ms.process_group_manager, "get_device_process_group", return_value=None
            ),
        ):
            layer = ms._MuseGatheredLinear(
                input_size=input_size,
                output_size=output_size,
                prefix=f"model.layers.2.mlp.{name}",
                tp_rank=rank,
                tp_size=mapping.world_size,
                tp_group=tuple(range(mapping.world_size)),
                layer_id=2,
                layer_count=62,
                replicate_for_owned_rows=False,
                workspace_rows=8,
                monokernel_launched=True,
            )
    finally:
        torch.set_default_dtype(previous)
    param = dict(layer.named_parameters())["weight"]
    pointer = param.data_ptr()
    pool = name == "pre_expert_proj"
    if pool:
        backing = layer.monokernel_weight()
        backing.fill_(float("nan"))
        initialize_dummy_weights(layer)
        initialize_dummy_integer_weights(layer)
        assert torch.isfinite(backing).all()
        assert torch.equal(backing[:rows], backing[rows:])
        with pytest.raises(ValueError, match="complete TP8 pool"):
            param.weight_loader(param, checkpoint[:rows])
    # Reload different contents to catch a stale twin or a broken view.
    for source in (checkpoint.flip(0), checkpoint):
        param.weight_loader(param, source)
        layer.quant_method.process_weights_after_loading(layer)
        local = layer._local_weight()
        backing = layer.monokernel_weight()
        assert (
            pointer == local.data_ptr() == layer.weight.data_ptr() == backing.data_ptr()
        )
        assert local.shape == (rows, input_size)
        assert local.untyped_storage().nbytes() == (2 if pool else 1) * local.nbytes
        assert torch.equal(local.cpu(), source.narrow(0, rank * rows, rows).cpu())
        if pool:
            assert torch.equal(
                backing[rows:].cpu(), source.narrow(0, (rank ^ 4) * rows, rows).cpu()
            )
    return backing


def _check_loader():
    Platform.override(
        PlatformInfo(
            vendor="amd",
            arch_version=ArchVersion(12, 5),
            device_name="gfx1250",
            device_count=4,
            total_memory=256 << 30,
            memory_bandwidth=18900,
            sm_count=256,
            max_threads_per_sm=1024,
            max_shared_memory_per_sm=327680,
        )
    )
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models import muse_spark as ms

    world = 8
    owned = dims.owned_of(world)
    g = torch.Generator().manual_seed(42)

    ckpt_post = torch.randn(
        int(dims.HIDDEN), int(dims.POOLED), generator=g, dtype=torch.bfloat16
    )
    ckpt_pool = torch.randn(
        int(dims.POOLED), int(dims.HIDDEN), generator=g, dtype=torch.bfloat16
    )
    across_four_nodes = Mapping(rank=0, world_size=world, nprocs_per_node=2)
    with pytest.raises(ValueError, match="two contiguous"):
        _load_projection(ms, across_four_nodes, ckpt_pool, "pre_expert_proj")
    shared = dict(
        world=world,
        full=False,
        qkvg=torch.randn(
            dims.qkvg_of(world), int(dims.HIDDEN), generator=g, dtype=torch.bfloat16
        ),
        o=torch.randn(
            int(dims.HIDDEN), dims.q_of(world), generator=g, dtype=torch.bfloat16
        ),
        alpha1=torch.randn(int(dims.HIDDEN), generator=g),
        beta1=torch.randn(int(dims.HIDDEN), generator=g),
        pre_gain=torch.randn(int(dims.HIDDEN), generator=g),
        router=torch.randn(int(dims.HIDDEN), int(dims.EXPERTS), generator=g),
        router_bias=torch.randn(int(dims.EXPERTS), generator=g),
        pool=ckpt_pool,
        post=ckpt_post,
        experts=(
            torch.empty(
                int(dims.EXPERTS),
                2 * dims.inter_of(world),
                int(dims.POOLED),
                dtype=torch.bfloat16,
                device="meta",
            ),
            torch.empty(
                int(dims.EXPERTS),
                int(dims.POOLED),
                dims.inter_of(world),
                dtype=torch.bfloat16,
                device="meta",
            ),
        ),
        pre_exp_gain=torch.randn(int(dims.POOLED), generator=g),
        pen_gain=torch.randn(int(dims.POOLED), generator=g),
        post_gain=torch.randn(int(dims.HIDDEN), generator=g),
        alpha2=torch.randn(int(dims.HIDDEN), generator=g),
        beta2=torch.randn(int(dims.HIDDEN), generator=g),
        in_gain=torch.randn(int(dims.HIDDEN), generator=g),
    )

    for rank in range(world):
        mapping = Mapping(rank=rank, world_size=world, nprocs_per_node=4)
        post_backing = _load_projection(ms, mapping, ckpt_post, "post_expert_proj")
        pool_backing = _load_projection(ms, mapping, ckpt_pool, "pre_expert_proj")
        rep = weights.pack_layer(**shared, rank=rank, pool_post_layout="replicated")
        shd = weights.pack_layer(
            **{
                **shared,
                "pool": pool_backing,
                "post": post_backing,
            },
            rank=rank,
            pool_post_layout="rank_shard",
        )
        assert shd.pool.data_ptr() == pool_backing.data_ptr()
        assert shd.post.data_ptr() == post_backing.data_ptr()
        assert torch.equal(shd.pool, rep.pool)
        assert torch.equal(shd.post, rep.post)
        assert torch.equal(shd.router, rep.router)
        assert shd.router.shape == (int(dims.EXPERTS), owned)
        assert torch.equal(shd.router, shared["router"].chunk(world)[rank].t())
        assert torch.equal(shd.alpha2, rep.alpha2)


def test_pool_release():
    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    if (
        torch.version.hip is None
        or not torch.cuda.is_available()
        or not current_platform().is_cdna5
    ):
        pytest.skip("requires gfx1250 and ROCm memory saver")
    try:
        from torch_memory_saver.utils import get_binary_path_from_package

        get_binary_path_from_package("preload")
    except (ImportError, RuntimeError) as exc:
        pytest.skip(f"installed torch_memory_saver has no ROCm/HIP hooks: {exc}")

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.configure_subprocess():
        subprocess.run([sys.executable, __file__, "release"], check=True)


def _check_release():
    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models import muse_spark as ms
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    if not current_platform().is_cdna5:
        raise RuntimeError("requires gfx1250")
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    mapping = Mapping(rank=7, world_size=8, nprocs_per_node=4)
    checkpoint = torch.randn(4096, 8192, dtype=torch.bfloat16)
    with saver.region(tag="weights", enable_cpu_backup=True), torch.device("cuda"):
        backing = _load_projection(ms, mapping, checkpoint, "pre_expert_proj")
    ptr, expected = backing.data_ptr(), backing.cpu()
    for _ in range(3):
        torch.cuda.synchronize()
        saver.pause()
        torch.cuda.empty_cache()
        assert not any(
            s["total_size"]
            for s in torch.cuda.memory_snapshot()
            if s["device"] == torch.cuda.current_device()
            and tuple(s["segment_pool_id"]) == (0, 0)
        )
        saver.resume()
        assert backing.data_ptr() == ptr and torch.equal(backing.cpu(), expected)


if __name__ == "__main__":
    if sys.argv[1:] == ["release"]:
        _check_release()
    else:
        _check_loader()
