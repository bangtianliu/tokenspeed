# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""DFlash2 lattice tree verify (TOKENSPEED_DFLASH_TREE): construction, mask
attention, acceptance and accepted-path compaction. One GPU."""

from __future__ import annotations

import heapq
import random

import numpy as np
import pytest
import torch

from tokenspeed.runtime.execution.drafter.dflash2_tree import build_lattice_tree
from tokenspeed.runtime.execution.tree_spec import TreeSpec, TreeSpecConfig
from tokenspeed.runtime.layers.attention.backends.paged.tree_verify_attention import (
    tree_verify_paged_attention,
    tree_verify_reference,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEV = "cuda"


# --------------------------------------------------------------------------
# 1. Tree construction: the AL1 estimate's heap construction, node for node.
# --------------------------------------------------------------------------
def _heap_tree(cand, logq, budget, k):
    """AL1 al1_analyze.tree_accept's construction, returning nodes in pop order."""
    steps = cand.shape[0]
    heap = []
    for c in np.argsort(-logq[0, 0], kind="stable")[:k]:
        heapq.heappush(heap, (-logq[0, 0, c], 0, int(c), -1))
    nodes = []
    while heap and len(nodes) < budget - 1:
        negp, step, lane, parent = heapq.heappop(heap)
        nid = len(nodes)
        nodes.append((step, lane, parent))
        if step + 1 < steps:
            row = logq[step + 1, lane]
            for c in np.argsort(-row, kind="stable")[:k]:
                heapq.heappush(heap, (negp - row[c], step + 1, int(c), nid))
    return nodes


@pytest.mark.parametrize("children", [2, 4])
@pytest.mark.parametrize("num_nodes", [8, 16])
def test_tree_matches_heap_reference(num_nodes, children):
    g = torch.Generator().manual_seed(num_nodes * 10 + children)
    bs, steps, k, vocab = 9, 7, 16, 1000
    cand = torch.randint(0, vocab, (bs, steps, k), generator=g)
    scores = torch.randn((bs, steps, k, k), generator=g) * 3
    tokens = torch.zeros((bs, num_nodes), dtype=torch.int64)
    parents = torch.zeros((bs, num_nodes), dtype=torch.int32)
    tokens_d, parents_d = tokens.to(DEV), parents.to(DEV)
    build_lattice_tree(
        cand.to(DEV), scores.to(DEV), num_nodes, children, vocab, tokens_d, parents_d
    )
    tokens, parents = tokens_d.cpu(), parents_d.cpu()
    logq = torch.log_softmax(scores.float(), -1).numpy()
    for b in range(bs):
        ref = _heap_tree(cand[b].numpy(), logq[b], num_nodes, children)
        assert len(ref) == num_nodes - 1
        assert parents[b, 0] == -1
        for i, (step, lane, parent) in enumerate(ref):
            assert tokens[b, i + 1] == cand[b, step, lane], (b, i)
            assert parents[b, i + 1] == parent + 1, (b, i)
            assert parents[b, i + 1] < i + 1


def test_tree_with_one_child_is_the_greedy_chain():
    g = torch.Generator().manual_seed(3)
    bs, steps, k = 5, 7, 16
    cand = torch.randint(0, 500, (bs, steps, k), generator=g).to(DEV)
    scores = torch.randn((bs, steps, k, k), generator=g).to(DEV)
    tokens = torch.zeros((bs, 8), dtype=torch.int64, device=DEV)
    parents = torch.zeros((bs, 8), dtype=torch.int32, device=DEV)
    build_lattice_tree(cand, scores, 8, 1, 500, tokens, parents)
    assert parents.tolist() == [list(range(-1, 7))] * bs
    lane = scores[:, 0, 0].argmax(-1)
    for s in range(steps):
        if s:
            lane = scores[torch.arange(bs), s, lane].argmax(-1)
        assert torch.equal(tokens[:, s + 1], cand[torch.arange(bs), s, lane])


# --------------------------------------------------------------------------
# 2. Tree-masked paged attention against an FP32 reference.
# --------------------------------------------------------------------------
def _random_tree(n, rng):
    return [-1] + [rng.randrange(0, i) for i in range(1, n)]


def _masks(parents):
    n = len(parents)
    out = []
    for i in range(n):
        m, j = 0, i
        while j >= 0:
            m |= 1 << j
            j = parents[j]
        out.append(m)
    return out


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("window_left", [-1, 9, 40])
@pytest.mark.parametrize("head_major", [False, True])
def test_tree_attention_matches_reference(kv_dtype, window_left, head_major):
    torch.manual_seed(0)
    rng = random.Random(1)
    n, hq, hkv, dim, page = 8, 8, 2, 64, 16
    lens = [8, 9, 30, 77, 150]
    bs = len(lens)
    max_pages = (max(lens) + page - 1) // page
    num_pages = bs * max_pages + 3
    shape = (num_pages, hkv, page, dim) if head_major else (num_pages, page, hkv, dim)
    k = (torch.randn(shape, device=DEV) * 0.5).to(kv_dtype)
    v = (torch.randn(shape, device=DEV) * 0.5).to(kv_dtype)
    if head_major:
        k, v = k.transpose(1, 2), v.transpose(1, 2)
    perm = torch.randperm(num_pages, device=DEV)[: bs * max_pages]
    page_table = perm.view(bs, max_pages).to(torch.int32)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=DEV)
    masks = []
    for _ in range(bs):
        masks += _masks(_random_tree(n, rng))
    mask = torch.tensor(masks, dtype=torch.int64, device=DEV)
    q = torch.randn((bs * n, hq, dim), device=DEV).to(
        kv_dtype if kv_dtype != torch.bfloat16 else torch.bfloat16
    )
    out = tree_verify_paged_attention(
        q,
        k,
        v,
        page_table,
        seq_lens,
        mask,
        n,
        0.125,
        window_left=window_left,
        k_scale=0.9,
        v_scale=1.1,
    )
    ref = tree_verify_reference(
        q,
        k,
        v,
        page_table,
        seq_lens,
        mask,
        n,
        0.125,
        window_left=window_left,
        k_scale=0.9,
        v_scale=1.1,
    )
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


def test_chain_mask_is_causal_verify():
    torch.manual_seed(1)
    n, hq, hkv, dim, page = 8, 4, 1, 64, 16
    bs, total = 2, 40
    k = torch.randn((8, page, hkv, dim), device=DEV, dtype=torch.bfloat16)
    v = torch.randn((8, page, hkv, dim), device=DEV, dtype=torch.bfloat16)
    page_table = torch.tensor([[0, 1, 2], [4, 5, 6]], dtype=torch.int32, device=DEV)
    seq_lens = torch.tensor([total, total], dtype=torch.int32, device=DEV)
    mask = torch.tensor(
        _masks(list(range(-1, n - 1))) * bs, dtype=torch.int64, device=DEV
    )
    q = torch.randn((bs * n, hq, dim), device=DEV, dtype=torch.bfloat16)
    out = tree_verify_paged_attention(q, k, v, page_table, seq_lens, mask, n, 0.125)
    for b in range(bs):
        keys = torch.cat([k[page_table[b, p]] for p in range(3)])[:total].float()
        vals = torch.cat([v[page_table[b, p]] for p in range(3)])[:total].float()
        for r in range(n):
            visible = total - n + r + 1
            s = (
                torch.einsum("hd,nd->hn", q[b * n + r].float(), keys[:visible, 0])
                * 0.125
            )
            ref = torch.softmax(s, -1) @ vals[:visible, 0]
            torch.testing.assert_close(
                out[b * n + r].float(), ref, atol=2e-2, rtol=2e-2
            )


# --------------------------------------------------------------------------
# 3. Acceptance: the sampling backend's tree walk.
# --------------------------------------------------------------------------
def test_verify_tree_accepts_longest_matching_path():
    from tokenspeed_kernel.ops.sampling.triton import verify_tree

    rng = random.Random(5)
    bs, n = 64, 8
    parents, cands, targets = [], [], []
    for _ in range(bs):
        p = _random_tree(n, rng)
        c = [rng.randrange(4) for _ in range(n)]
        t = [rng.randrange(4) for _ in range(n)]
        parents.append(p), cands.append(c), targets.append(t)
    predict = torch.zeros(bs * n, dtype=torch.int32, device=DEV)
    acc = torch.zeros(bs, dtype=torch.int32, device=DEV)
    path = torch.full((bs, n), -1, dtype=torch.int32, device=DEV)
    verify_tree(
        predict,
        acc,
        path,
        torch.tensor(cands, dtype=torch.int32, device=DEV),
        torch.tensor(parents, dtype=torch.int32, device=DEV),
        torch.tensor(targets, dtype=torch.int32, device=DEV).view(-1),
    )
    for b in range(bs):
        node, ref_path = 0, [0]
        while True:
            kids = [
                j
                for j in range(n)
                if parents[b][j] == node and cands[b][j] == targets[b][node]
            ]
            if not kids:
                break
            node = min(kids)  # the walk takes the first matching child
            ref_path.append(node)
        assert int(acc[b]) == len(ref_path), b
        assert path[b, : len(ref_path)].tolist() == ref_path
        assert predict[b * n : b * n + len(ref_path)].tolist() == [
            targets[b][j] for j in ref_path
        ]


# --------------------------------------------------------------------------
# 4. End to end on a toy 2-layer model: tree verify + acceptance + compaction
#    leaves the same KV, hidden rows and committed tokens as a chain verify of
#    the accepted path.
# --------------------------------------------------------------------------
class _Toy:
    def __init__(self, vocab=64, hidden=128, hq=4, hkv=2, dim=64, seed=0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        r = lambda *s: (torch.randn(*s, generator=g) / s[0] ** 0.5).to(DEV)
        self.emb = r(vocab, hidden) * 4
        self.layers = [
            dict(
                wq=r(hidden, hq * dim),
                wk=r(hidden, hkv * dim),
                wv=r(hidden, hkv * dim),
                wo=r(hq * dim, hidden),
            )
            for _ in range(2)
        ]
        self.head = r(hidden, vocab)
        self.hq, self.hkv, self.dim = hq, hkv, dim

    def rope(self, x, pos):
        d = x.shape[-1]
        inv = 1.0 / (10000 ** (torch.arange(0, d, 2, device=DEV).float() / d))
        ang = pos.float()[:, None] * inv[None]
        cos, sin = ang.cos()[:, None], ang.sin()[:, None]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)

    def forward(
        self, tokens, positions, caches, slots, page_table, seq_lens, mask, n, windows
    ):
        x = self.emb[tokens]
        for li, (layer, (kc, vc), wl) in enumerate(zip(self.layers, caches, windows)):
            q = self.rope((x @ layer["wq"]).view(-1, self.hq, self.dim), positions)
            k = self.rope((x @ layer["wk"]).view(-1, self.hkv, self.dim), positions)
            v = (x @ layer["wv"]).view(-1, self.hkv, self.dim)
            page = kc.shape[1]
            kc[slots // page, slots % page] = k.to(kc.dtype)
            vc[slots // page, slots % page] = v.to(vc.dtype)
            o = tree_verify_paged_attention(
                q.to(kc.dtype),
                kc,
                vc,
                page_table,
                seq_lens,
                mask,
                n,
                self.dim**-0.5,
                window_left=wl,
                out_dtype=torch.float32,
            )
            x = x + o.view(-1, self.hq * self.dim) @ layer["wo"]
        return x, (x @ self.head).argmax(-1).to(torch.int32)


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_tree_verify_compaction_matches_chain_recompute(kv_dtype):
    from tokenspeed_kernel.ops.kvcache.triton import compact_window_rows
    from tokenspeed_kernel.ops.sampling.triton import verify_tree

    torch.manual_seed(0)
    rng = random.Random(7)
    toy = _Toy()
    n, page, prefix_len, bs = 8, 16, 37, 3
    windows = (12, -1)  # layer 0 slides, layer 1 sees the full history
    max_pages = 4
    num_pages = bs * max_pages
    caches = [
        tuple(
            (torch.randn((num_pages, page, toy.hkv, toy.dim), device=DEV) * 0.3).to(
                kv_dtype
            )
            for _ in range(2)
        )
        for _ in range(2)
    ]
    page_table = (
        torch.randperm(num_pages, device=DEV).view(bs, max_pages).to(torch.int32)
    )
    seq_lens = torch.full((bs,), prefix_len + n, dtype=torch.int32, device=DEV)
    win_pos = prefix_len + torch.arange(n, device=DEV)
    slots = torch.cat(
        [
            page_table[b, win_pos // page].long() * page + win_pos % page
            for b in range(bs)
        ]
    )

    # Draft trees whose first branch at each node follows the target (a long
    # accepted path), every node's token fixed once its ancestors are.
    parents = [[-1] + [rng.randrange(0, i) for i in range(1, n)] for _ in range(bs)]
    tokens = torch.randint(0, 64, (bs, n), device=DEV, dtype=torch.int32)
    spec = TreeSpec(
        TreeSpecConfig(topk=1, num_steps=n - 1, num_nodes=n),
        max_bs=bs,
        device=torch.device(DEV),
    )
    parent_map = torch.tensor(parents, dtype=torch.int32, device=DEV)
    pool_rows = torch.arange(bs, device=DEV)
    positions = (prefix_len + torch.arange(n, device=DEV)).repeat(bs).to(torch.int64)
    spec.load_step(bs, pool_rows, parent_map, positions)
    work = [tuple(t.clone() for t in c) for c in caches]
    for i in range(1, n):
        _, picks = toy.forward(
            tokens.view(-1).long(),
            positions,
            work,
            slots,
            page_table,
            seq_lens,
            spec.mask_buf[: bs * n],
            n,
            windows,
        )
        for b in range(bs):
            p = parents[b][i]
            if [
                j
                for j in range(1, i)
                if parents[b][j] == p and tokens[b, j] == picks[b * n + p]
            ]:
                continue  # a sibling already follows the target here
            if rng.random() < 0.8:
                tokens[b, i] = picks[b * n + p]
    tree_caches = [tuple(t.clone() for t in c) for c in caches]
    hidden, picks = toy.forward(
        tokens.view(-1).long(),
        positions,
        tree_caches,
        slots,
        page_table,
        seq_lens,
        spec.mask_buf[: bs * n],
        n,
        windows,
    )

    predict = torch.zeros(bs * n, dtype=torch.int32, device=DEV)
    acc = torch.zeros(bs, dtype=torch.int32, device=DEV)
    path = torch.full((bs, n), -1, dtype=torch.int32, device=DEV)
    verify_tree(predict, acc, path, tokens, spec.parent_buf[:bs], picks)
    assert int(acc.max()) >= 3, acc  # the test exercises real paths

    buffers = [t for c in tree_caches for t in c]
    addresses = torch.tensor(
        [t.data_ptr() for t in buffers], dtype=torch.int64, device=DEV
    )
    compact_window_rows(
        addresses, slots, path, row_bytes=toy.hkv * toy.dim * buffers[0].element_size()
    )
    spec.compact_rows(path, hidden, positions)
    assert torch.equal(positions, (prefix_len + torch.arange(n, device=DEV)).repeat(bs))

    for b in range(bs):
        a = int(acc[b])
        nodes = path[b, :a].tolist()
        chain_tokens = tokens[b, nodes].long()
        chain_caches = [tuple(t.clone() for t in c) for c in caches]
        chain_mask = torch.tensor(
            _masks(list(range(-1, a - 1))), dtype=torch.int64, device=DEV
        )
        chain_slots = slots[b * n : b * n + a]
        chain_hidden, chain_picks = toy.forward(
            chain_tokens,
            prefix_len + torch.arange(a, device=DEV),
            chain_caches,
            chain_slots,
            page_table[b : b + 1],
            torch.tensor([prefix_len + a], dtype=torch.int32, device=DEV),
            chain_mask,
            a,
            windows,
        )
        # Committed tokens: the target's picks along the path are the chain's.
        assert predict[b * n : b * n + a].tolist() == chain_picks.tolist()
        torch.testing.assert_close(
            hidden[b * n : b * n + a], chain_hidden, atol=1e-3, rtol=1e-3
        )
        for (tk, tv), (ck, cv) in zip(tree_caches, chain_caches):
            ps, ss = chain_slots // page, chain_slots % page
            for t, c in ((tk, ck), (tv, cv)):
                torch.testing.assert_close(
                    t[ps, ss].float(), c[ps, ss].float(), atol=0.07, rtol=0.07
                )
                # Rows are bit-identical bar FP rounding at the cast.
                same = (
                    (t[ps, ss].view(torch.uint8) == c[ps, ss].view(torch.uint8))
                    .float()
                    .mean()
                )
                assert same > 0.98, float(same)
