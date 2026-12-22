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

"""Decode table lengths and their lifetime across memory release."""

import gc
import subprocess
import sys
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups

import pytest
import torch

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.paged.mha import MHAAttnBackend
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
from tokenspeed.runtime.models.muse_spark_monokernel import MAX_ROWS, row_lengths
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

register_cuda_ci(est_time=20, suite="runtime-1gpu")


def _router(device, width):
    component = MHAConfig(
        backend_name="triton",
        num_attention_heads=2,
        num_kv_heads=2,
        head_dim=8,
        attn_tp_size=1,
    )
    config = AttnConfig(
        device=device,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        context_len=512,
        max_bs=3,
        max_resident_requests=3,
        speculative_num_draft_tokens=width,
        is_draft=False,
        components=(component,),
    )
    router = CacheGroupRouter(
        lambda gid, grain: MHAAttnBackend(config, component, kernel_page_size=grain),
        is_draft=False,
        spec_num_tokens=width,
        device=device,
        consumed_group_ids=None,
    )
    groups = (
        CacheGroupSpec("full", "full_history", 128, 1, replayable=False),
        CacheGroupSpec("window", "sliding_window", 128, 1, 128, replayable=False),
    )
    router.set_cache_pool(make_mha_pool_for_groups(groups, device=device))
    router.init_cuda_graph_state(3)
    return router


def _refresh(router, lengths, live, *, replay):
    slots = torch.arange(len(lengths), dtype=torch.int64, device=lengths.device)
    blocks = {
        gid: torch.ones((live, 4), dtype=torch.int32, device=lengths.device)
        for gid in router.leaves
    }
    router.refresh_decode_metadata(
        len(lengths),
        live,
        slots,
        lengths,
        forward_mode=ForwardMode.DECODE,
        block_tables=blocks,
        for_graph_replay=replay,
    )


@pytest.mark.parametrize("width,bs", [(1, 1), (8, 1), (8, 2), (3, 2)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_chain_lengths_match_leaf_on_padding_and_replay(width, bs, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU required")
    router = _router(device, width)
    offsets = torch.arange(1 - MAX_ROWS, 1, device=device, dtype=torch.int32)
    lengths = torch.zeros(bs, dtype=torch.int32, device=device)
    ptrs = {}
    graph = None
    copied = torch.empty((2, bs * width), dtype=torch.int32, device=device)
    for replay, live in [(False, bs), (True, 0), (True, bs - 1), (True, bs)]:
        lengths.zero_()
        lengths[:live].fill_(123 if replay else 77)
        _refresh(router, lengths, live, replay=replay)
        if device == "cuda" and replay:
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for out, (gid, leaf) in zip(copied, router.leaves.items()):
                        view = router.group_view(gid, bs)
                        out.copy_(
                            view.row_lengths
                            if width > 1
                            else leaf.forward_decode_metadata.seq_lens
                        )
            graph.replay()
        for index, (gid, leaf) in enumerate(router.leaves.items()):
            seq = leaf.forward_decode_metadata.seq_lens
            expected = row_lengths(seq, offsets, bs, width)
            prepared = router.group_view(gid, bs).row_lengths
            if width == 1:
                assert prepared is None
                prepared = seq
            assert prepared.data_ptr() == ptrs.setdefault(gid, prepared.data_ptr())
            assert prepared.data_ptr() % 16 == 0
            torch.testing.assert_close(prepared, expected, atol=0, rtol=0)
            if graph is not None:
                torch.testing.assert_close(copied[index], expected, atol=0, rtol=0)
    assert len(set(ptrs.values())) == 2


def _check_release():
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("attention_state"):
        router = _router("cuda", 8)
        lengths = torch.tensor([45, 0], device="cuda", dtype=torch.int32)
        result = torch.empty((2, 16), device="cuda", dtype=torch.int32)
    _refresh(router, lengths, 1, replay=True)
    views = [router.group_view(gid, 2).row_lengths for gid in router.leaves]
    pointers = [view.data_ptr() for view in views]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for out, view in zip(result, views):
            out.copy_(view)
    for step in range(2):
        graph.replay()
        expected = result.cpu()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        assert (
            sum(
                s["total_size"]
                for s in torch.cuda.memory_snapshot()
                if s["device"] == torch.cuda.current_device()
                and tuple(s["segment_pool_id"]) == (0, 0)
            )
            == 0
        )
        saver.resume()
        for i, view in enumerate(views):
            assert view.data_ptr() == pointers[i]
            assert torch.equal(view.cpu(), expected[i])
        lengths[0] = 67 + step
        _refresh(router, lengths, 1, replay=True)
        graph.replay()
        assert result[:, 7].tolist() == [67 + step] * 2


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM hooks",
)
def test_chain_lengths_survive_release_and_resume():
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_decode_chain_lengths import _check_release; _check_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=180,
        )
