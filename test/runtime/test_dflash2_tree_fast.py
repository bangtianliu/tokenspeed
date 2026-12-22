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

"""Compare the fused DFlash2 lattice tree builder (one Triton launch) with the
torch builder, and its graph capture."""

import heapq

import numpy as np
import pytest
import torch

from tokenspeed.runtime.execution.drafter.dflash2_tree import (
    build_lattice_tree,
    build_lattice_tree_fused,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def _both(cand, scores, n, children, logq):
    bs = cand.shape[0]
    out = []
    for fn in (build_lattice_tree, build_lattice_tree_fused):
        toks = torch.full((bs, n), -7, dtype=torch.int64, device="cuda")
        par = torch.full((bs, n), -7, dtype=torch.int32, device="cuda")
        kw = {}
        if fn is build_lattice_tree_fused and logq:
            kw = dict(logq=torch.log_softmax(scores.float(), -1))
        fn(cand, scores, n, children, 1 << 20, toks, par, **kw)
        out.append((toks[:, 1:].cpu(), par.cpu()))
    return out


@pytest.mark.parametrize("n,children", [(8, 4), (8, 2), (8, 1), (16, 4), (4, 3)])
@pytest.mark.parametrize("logq", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_builder_equals_torch(n, children, logq, dtype):
    g = torch.Generator(device="cuda").manual_seed(n * 10 + children)
    bs, steps, k = 257, 7, 16
    cand = torch.randint(0, 1 << 20, (bs, steps, k), device="cuda", generator=g)
    scores = (torch.randn((bs, steps, k, k), device="cuda", generator=g) * 3).to(dtype)
    (tt, tp), (ft, fp) = _both(cand, scores, n, children, logq)
    assert torch.equal(tp, fp)
    assert torch.equal(tt, ft)


def _heap_tree(cand, logq, budget, k):
    """AL1's heapq construction; top-k with the lower lane first on ties."""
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


def test_fused_builder_tie_order_matches_heapq():
    """Quantized scores make many exact ties, in the pops and in the top-k."""
    g = torch.Generator(device="cuda").manual_seed(5)
    bs, steps, k = 128, 7, 16
    cand = (
        torch.arange(steps * k, device="cuda")
        .view(1, steps, k)
        .expand(bs, -1, -1)
        .contiguous()
    )
    scores = torch.randint(0, 3, (bs, steps, k, k), device="cuda", generator=g).float()
    logq = torch.log_softmax(scores, -1)
    toks = torch.zeros((bs, 8), dtype=torch.int64, device="cuda")
    par = torch.zeros((bs, 8), dtype=torch.int32, device="cuda")
    build_lattice_tree_fused(cand, scores, 8, 4, 1 << 20, toks, par, logq=logq)
    lq = logq.cpu().numpy()
    for b in range(bs):
        ref = _heap_tree(cand[b].cpu().numpy(), lq[b], 8, 4)
        assert [s * k + l for s, l, _ in ref] == toks[b, 1:].tolist()
        assert [-1] + [p + 1 for _, _, p in ref] == par[b].tolist()


def test_fused_builder_captures_in_a_graph():
    g = torch.Generator(device="cuda").manual_seed(2)
    cand = torch.randint(0, 1000, (4, 7, 16), device="cuda", generator=g)
    scores = torch.randn((4, 7, 16, 16), device="cuda", generator=g)
    toks = torch.zeros((4, 8), dtype=torch.int64, device="cuda")
    par = torch.zeros((4, 8), dtype=torch.int32, device="cuda")
    build_lattice_tree_fused(cand, scores, 8, 4, 1000, toks, par)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        build_lattice_tree_fused(cand, scores, 8, 4, 1000, toks, par)
    for seed in range(3):
        scores.copy_(torch.randn(scores.shape, device="cuda", generator=g))
        graph.replay()
        rt = torch.zeros_like(toks)
        rp = torch.zeros_like(par)
        build_lattice_tree(cand, scores, 8, 4, 1000, rt, rp)
        assert torch.equal(rt[:, 1:], toks[:, 1:]) and torch.equal(rp, par)
