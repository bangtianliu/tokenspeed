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

"""draft refresh skip invalidation, state-group exclusion, and gather_clamped_decode_inputs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.model_executor import ModelExecutor
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
    CacheRuntimeContract,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec


def _contract(*groups):
    return CacheRuntimeContract(
        prefix_granularity=128,
        num_lcm_blocks=128,
        token_capacity=16384,
        group_specs=groups,
        group_page_counts={g.group_id: 129 for g in groups},
        group_packing={g.group_id: 1 for g in groups},
    )


class _FakeStacks:
    def __init__(self, group_ids=("full_attention",), max_bs=4, max_pages=16):
        self.group_ids = group_ids
        self.tables = torch.zeros(
            (len(group_ids), max_bs, max_pages), dtype=torch.int32
        )

    def fill(self, bs, live_bs, block_tables):
        for i, gid in enumerate(self.group_ids):
            self.tables[i, :bs].zero_()
            if live_bs > 0:
                src = block_tables[gid]
                self.tables[i, :live_bs, : src.shape[1]].copy_(src[:live_bs])

    def fill_decode(
        self, bs, actual_bs, block_tables, seq_lens, tokens_per_req, *, targets
    ):
        self.fill(bs, actual_bs, block_tables)

    def table(self, gid, bs):
        return self.tables[self.group_ids.index(gid), :bs]

    def decode_locations(self, gid, bs, n):
        return torch.zeros(bs * n, dtype=torch.int64)


class _FakeLeaf:
    decode_seq_lens_floor = 1

    def __init__(self):
        self.refresh_calls = 0

    def decode_buffer_targets(self, bs):
        return None

    def refresh_decode_metadata(self, bs, actual_bs, seq_lens, table, **kwargs):
        self.refresh_calls += 1

    def publish_decode_metadata(self, bs, seq_lens, **kwargs):
        self.refresh_calls += 1

    def set_request_slots(self, slots):
        pass

    def init_forward_metadata(self, *args, **kwargs):
        pass

    def init_forward_metadata_capture_cuda_graph(self, *args, **kwargs):
        pass


def _make_router(group_ids=("full_attention",)) -> tuple[CacheGroupRouter, _FakeLeaf]:
    leaf = _FakeLeaf()
    router = CacheGroupRouter(
        lambda gid, gran: leaf,
        is_draft=True,
        spec_num_tokens=8,
        device=torch.device("cpu"),
        consumed_group_ids=None,
    )
    router.leaves = {gid: leaf for gid in group_ids}
    router._stacks = _FakeStacks(group_ids=group_ids)
    router._fused_prep_in_captured_graphs.add(("decode", 1))
    router._fused_prep_in_captured_graphs.add(("decode", 2))
    return router, leaf


def _key(bs: int, padded_bs: int, slots: tuple[int, ...], arr: np.ndarray):
    cols = arr.shape[1]
    spans = np.array([cols] * bs, dtype=np.int32)
    return (
        padded_bs,
        (
            bs,
            slots,
            (
                (
                    "full_attention",
                    cols,
                    tuple(arr.shape),
                    arr.tobytes(),
                    tuple(spans.shape),
                    spans.tobytes(),
                ),
            ),
        ),
    )


def _fresh_table(bs: int, arr: np.ndarray) -> torch.Tensor:
    out = torch.zeros((bs, 16), dtype=torch.int32)
    out[:bs, : arr.shape[1]].copy_(torch.from_numpy(arr.copy()))
    return out


def test_draft_refresh_skip_and_exact_invalidation_cpu():
    """Verify every required transition invalidates the remembered draft table
    key and leaves self.stacks.tables equal to a fresh refresh (torch.equal)."""
    router, _ = _make_router()
    seq_lens = torch.tensor([64, 64], dtype=torch.int32)

    def run_step(
        bs: int,
        padded_bs: int,
        slots: tuple[int, ...],
        arr: np.ndarray,
        *,
        use_graph=True,
    ):
        key = _key(bs, padded_bs, slots, arr)
        bt = {"full_attention": torch.from_numpy(arr.copy())}
        slot_t = torch.tensor(list(slots) + [0] * (padded_bs - bs), dtype=torch.int64)
        skipped = router.can_skip_draft_decode_refresh(
            key, graph_key=("decode", padded_bs), use_graph=use_graph
        )
        if not skipped:
            router.refresh_decode_metadata(
                padded_bs,
                bs,
                slot_t,
                seq_lens[:padded_bs],
                forward_mode=ForwardMode.DECODE,
                block_tables=bt,
                for_graph_replay=use_graph,
                draft_table_key=key,
            )
        assert torch.equal(
            router.stacks.table("full_attention", bs), _fresh_table(bs, arr)
        )
        return skipped

    a0 = np.array([[10, 20]], dtype=np.int32)
    assert run_step(1, 1, (1,), a0) is False
    assert run_step(1, 1, (1,), a0) is True
    # Mutating a reused host buffer in place does not fool the own bytes copy
    reused = a0.copy()
    reused[0, 1] = 99
    assert run_step(1, 1, (1,), reused) is False
    assert run_step(1, 1, (1,), reused) is True

    # 1. Append a page
    a_append = np.array([[10, 99, 30]], dtype=np.int32)
    assert run_step(1, 1, (1,), a_append) is False
    # 2. Shrink
    a_shrink = np.array([[10, 99]], dtype=np.int32)
    assert run_step(1, 1, (1,), a_shrink) is False
    # 3. Swap two pages at the same length
    a_swap = np.array([[99, 10]], dtype=np.int32)
    assert run_step(1, 1, (1,), a_swap) is False
    # 4. Change slot
    assert run_step(1, 1, (2,), a_swap) is False
    # 5. 2 -> 1 rows
    a_two = np.array([[99, 10], [40, 50]], dtype=np.int32)
    assert run_step(2, 2, (2, 3), a_two) is False
    assert run_step(2, 2, (2, 3), a_two) is True
    assert run_step(1, 1, (2,), a_swap) is False
    # 6. Prefill between two decodes
    router.invalidate_draft_table_cache(clear_graphs=False)
    assert run_step(1, 1, (2,), a_swap) is False
    assert run_step(1, 1, (2,), a_swap) is True
    # 7. Idle replay (actual_bs=0) clears cache
    router.refresh_decode_metadata(
        1,
        0,
        torch.tensor([0], dtype=torch.int64),
        seq_lens[:1],
        forward_mode=ForwardMode.DECODE,
        block_tables={},
        for_graph_replay=True,
    )
    assert run_step(1, 1, (2,), a_swap) is False
    # 8. fused draft preparation absent from graph (different variant or padded_bs) -> never skips
    assert (
        router.can_skip_draft_decode_refresh(
            _key(1, 1, (2,), a_swap), graph_key=("packed", 1), use_graph=True
        )
        is False
    )
    assert (
        router.can_skip_draft_decode_refresh(
            _key(1, 4, (2,), a_swap), graph_key=("decode", 4), use_graph=True
        )
        is False
    )
    # 9. Recapture drops the prior mark. Failed capture must leave it cleared.
    router.set_capturing_graph_key(("decode", 1))
    assert router.has_fused_prep_in_captured_graph(("decode", 1)) is False
    router._pending_fused_prep_capture = True
    # Simulate failed capture (no commit_captured_graph_key)
    router.set_capturing_graph_key(None)
    assert router.has_fused_prep_in_captured_graph(("decode", 1)) is False
    # Successful capture commits fused draft preparation
    router.set_capturing_graph_key(("decode", 1))
    router._pending_fused_prep_capture = True
    router.commit_captured_graph_key()
    router.set_capturing_graph_key(None)
    assert router.has_fused_prep_in_captured_graph(("decode", 1)) is True
    # 10. _forget_bound_pool_state clears both key and _fused_prep_in_captured_graphs
    router._forget_bound_pool_state()
    assert router.has_fused_prep_in_captured_graph(("decode", 1)) is False


def test_state_group_returns_no_draft_table_key_cpu():
    """If any draft cache group is a state group (mutated on-device by
    masked_state_tables), always rebuild the tables."""
    router, _ = _make_router(group_ids=("full_attention", "linear_state"))
    ex = object.__new__(ModelExecutor)
    ex._validate_page_ids = False
    ex.draft_attn_backend = router
    ex._cache_runtime_contract = _contract(
        CacheGroupSpec("full_attention", "full_history", 128, 1, replayable=False),
        CacheGroupSpec("linear_state", "state", replayable=False),
    )
    arr = np.array([[1, 2]], dtype=np.int32)
    sp = np.array([2], dtype=np.int32)
    # C++ ForwardOp cannot be constructed from Python without a full scheduler; stub supplies only read fields.
    fop = SimpleNamespace(
        num_extends=lambda: 0,
        request_pool_indices=[1],
        block_table_windows=lambda: {
            "full_attention": (arr, 2),
            "linear_state": (arr, 2),
        },
        block_table_spans=lambda: {"full_attention": sp, "linear_state": sp},
    )
    assert ex._build_decode_table_key(fop, 1) is None

    # Non-state group only -> returns a valid key
    ex._cache_runtime_contract = _contract(
        CacheGroupSpec("full_attention", "full_history", 128, 1, replayable=False)
    )
    router_paged, _ = _make_router(group_ids=("full_attention",))
    ex.draft_attn_backend = router_paged
    assert ex._build_decode_table_key(fop, 1) is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("width", [1, 7, 8])
@pytest.mark.parametrize("bs", [1, 2, 8, 16])
@pytest.mark.parametrize("cand_smaller", [False, True])
def test_gather_clamped_decode_inputs_gpu(width: int, bs: int, cand_smaller: bool):
    from tokenspeed_kernel.ops.metadata import gather_clamped_decode_inputs

    input_vocab = 200
    cand_vocab = 120 if cand_smaller else 200
    gen = torch.Generator(device="cpu").manual_seed(
        400 + 31 * width + 7 * bs + int(cand_smaller)
    )
    fmap = torch.randint(-25, 260, (bs + 6, width), generator=gen, dtype=torch.int32)
    # Plant explicit edge cases: -1 and too-large ids in col 0 and cols 1..
    fmap[1, 0] = -1
    fmap[2, 0] = input_vocab + 15
    if width > 1:
        fmap[1, 1] = -1
        fmap[2, 1] = cand_vocab + 10
        fmap[1, width - 1] = input_vocab + 50
    fmap = fmap.cuda()
    # Out-of-order slots
    slots = torch.randperm(bs, generator=gen, dtype=torch.int64) + 1
    slots = slots.cuda()

    ref = torch.empty((bs, width), dtype=torch.int32, device="cuda")
    torch.index_select(fmap, 0, slots, out=ref)
    if width > 1 and cand_vocab < input_vocab:
        ref[:, 1:].clamp_(0, cand_vocab - 1)
    ref.clamp_(0, input_vocab - 1)

    got = torch.empty(bs * width, dtype=torch.int32, device="cuda")
    gather_clamped_decode_inputs(fmap, slots, got, input_vocab, cand_vocab)
    assert torch.equal(got.view(bs, width), ref)
