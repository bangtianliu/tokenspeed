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

"""DFlash2 lattice tree verify (``TOKENSPEED_DFLASH_TREE=1``, default off).

DFlash2 scores a lattice every round: ``S`` draft positions x ``K`` candidate
tokens, with ``K x K`` transition scores between neighbouring positions. The
chain walk verifies its single best path. Here the same lattice is verified as
a token tree of ``N`` nodes (the anchor plus ``N - 1`` drafted nodes, ``N`` the
verify width, so the verify block keeps its rows):

* ``q = softmax(scores)`` over the ``K`` edges out of a lane (the q the
  sampled walk draws from at temperature 1);
* best-first expansion by cumulative ``log q``: the root offers the top
  ``children`` lanes of step 0, every popped node offers the top ``children``
  lanes of the next step out of its own lane; the first ``N - 1`` pops are the
  nodes, numbered in pop order (a parent precedes its children). Ties pop
  the lower ``(step, lane, parent)`` first, as ``heapq`` over
  ``(-logq, step, lane, parent)`` does (the AL1 estimate's construction).

The tree then rides the generic draft-tree runtime (``TreeSpec``,
``docs/design/tree-speculation.md``): positions follow depth, the verify
attention takes the ancestor mask, the sampling backend accepts the longest
root path the target agrees with, and the accepted path is compacted to the
window's front (target KV per cache group, target hidden rows, positions)
before the drafter writes its context, so everything after verify sees a
chain. ``TOKENSPEED_DFLASH_TREE_CHAIN=1`` keeps the chain walk's path as a
chain-shaped tree through the same machinery (a numerics control).
"""

from __future__ import annotations

import torch

from tokenspeed.runtime.layers.attention.backends.paged.tree_verify_attention import (
    dflash_tree_chain_control,
    dflash_tree_children,
    dflash_tree_enabled,
    dflash_tree_fused_build,
)
from tokenspeed.runtime.utils.triton import tl, triton

__all__ = [
    "dflash_tree_enabled",
    "dflash_tree_chain_control",
    "dflash_tree_children",
    "build_lattice_tree",
    "build_lattice_tree_fused",
    "dflash_tree_fused_build",
]


_NEG_INF = float("-inf")


def build_lattice_tree(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    num_nodes: int,
    children: int,
    vocab_size: int,
    out_tokens: torch.Tensor,
    out_parents: torch.Tensor,
) -> None:
    """Best-first tree over a DFlash2 lattice, for every request at once.

    Args:
        candidate_ids: ``[bs, S, K]`` candidate token ids per draft step.
        scores: ``[bs, S, K, K]`` transition scores; ``scores[b, s, i, j]``
            scores lane ``j`` of step ``s`` after lane ``i`` of step ``s - 1``
            (step 0 reads row 0: every row is the anchor's).
        num_nodes: ``N``, the anchor included.
        children: lanes each node offers (top-k of its transition row).
        vocab_size: draft tokens are clamped to ``[0, vocab_size)``.
        out_tokens: ``[bs, N]`` int, columns ``1 .. N-1`` written (column 0,
            the anchor, is the caller's).
        out_parents: ``[bs, N]`` int32, written (``-1`` for the root).
    """
    bs, num_steps, k = candidate_ids.shape
    device = candidate_ids.device
    drafted = num_nodes - 1
    children = min(children, k)
    logq = torch.log_softmax(scores.float(), dim=-1)
    cap = children * (drafted + 1)
    f_logp = torch.full((bs, cap), _NEG_INF, dtype=torch.float32, device=device)
    f_step = torch.zeros((bs, cap), dtype=torch.int64, device=device)
    f_lane = torch.zeros((bs, cap), dtype=torch.int64, device=device)
    f_parent = torch.full((bs, cap), -1, dtype=torch.int64, device=device)
    f_live = torch.zeros((bs, cap), dtype=torch.bool, device=device)
    rows = torch.arange(bs, device=device)

    top_v, top_i = torch.topk(logq[:, 0, 0, :], children, dim=-1)
    f_logp[:, :children] = top_v
    f_lane[:, :children] = top_i
    f_live[:, :children] = True

    node_step = torch.zeros((bs, drafted), dtype=torch.int64, device=device)
    node_lane = torch.zeros((bs, drafted), dtype=torch.int64, device=device)
    node_parent = torch.full((bs, drafted), -1, dtype=torch.int64, device=device)
    # Tie order: (step, lane, parent) ascending, as heapq breaks ties.
    tie_scale_lane = drafted + 1
    tie_scale_step = k * tie_scale_lane
    big = torch.iinfo(torch.int64).max
    for n in range(drafted):
        # NaN scores (padding) rank last but stay poppable, so every node is written.
        logp = torch.where(f_live, torch.nan_to_num(f_logp, nan=-1e30), _NEG_INF)
        best = logp.max(dim=-1, keepdim=True).values
        tie = f_live & (logp == best)
        code = f_step * tie_scale_step + f_lane * tie_scale_lane + (f_parent + 1)
        pick = torch.where(tie, code, big).argmin(dim=-1)
        step = f_step[rows, pick]
        lane = f_lane[rows, pick]
        node_step[:, n] = step
        node_lane[:, n] = lane
        node_parent[:, n] = f_parent[rows, pick]
        picked_logp = logp[rows, pick]
        f_live[rows, pick] = False
        if n == drafted - 1:
            break
        nxt = (step + 1).clamp(max=num_steps - 1)
        row_q = logq[rows, nxt, lane]  # [bs, K]
        c_v, c_i = torch.topk(row_q, children, dim=-1)
        has_next = (step + 1 < num_steps).unsqueeze(-1)
        base = children * (n + 1)
        sl = slice(base, base + children)
        f_logp[:, sl] = torch.where(has_next, picked_logp.unsqueeze(-1) + c_v, _NEG_INF)
        f_step[:, sl] = nxt.unsqueeze(-1)
        f_lane[:, sl] = c_i
        f_parent[:, sl] = n
        f_live[:, sl] = has_next.expand(-1, children)

    tokens = candidate_ids[rows.unsqueeze(-1), node_step, node_lane]
    out_tokens[:, 1:num_nodes] = tokens.clamp(0, vocab_size - 1).to(out_tokens.dtype)
    out_parents[:, 0] = -1
    out_parents[:, 1:num_nodes] = (node_parent + 1).to(out_parents.dtype)


def chain_parents(out_parents: torch.Tensor) -> None:
    """Write the chain ``parent[i] = i - 1`` into ``[bs, N]`` parents."""
    n = out_parents.shape[1]
    out_parents.copy_(
        torch.arange(
            -1, n - 1, dtype=out_parents.dtype, device=out_parents.device
        ).expand_as(out_parents)
    )


@triton.jit
def _row_log_softmax(x, ok):
    """``log_softmax`` of a lattice row in torch's form, ``x - max - log(sum
    exp(x - max))``, over the lanes ``ok`` names."""
    m = tl.max(tl.where(ok, x, float("-inf")), axis=0)
    e = tl.where(ok, tl.exp(x - m), 0.0)
    return x - m - tl.log(tl.sum(e, axis=0))


@triton.jit
def _lattice_tree_kernel(
    cand_ptr,
    s_cb,
    s_cs,
    s_ck,
    scores_ptr,
    s_sb,
    s_ss,
    s_si,
    s_sj,
    logq_ptr,
    tok_ptr,
    s_tb,
    par_ptr,
    s_pb,
    vocab_size,
    S: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    CAP: tl.constexpr,
    LOGQ: tl.constexpr,
):
    """One request's best-first tree, in registers: the frontier is ``CAP``
    slots (the root's ``C`` children, then ``C`` a pop), the nodes are the
    first ``N - 1`` pops. Same rule and tie order as ``build_lattice_tree``.
    ``LOGQ``: ``logq_ptr`` holds torch's ``log_softmax(scores)`` (same
    strides as the scores); else each row read is normalized here."""
    b = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, KP)
    lane_ok = lanes < K
    slot = tl.arange(0, CAP)
    BIG: tl.constexpr = 1 << 30

    if LOGQ:
        lq = tl.load(logq_ptr + b * s_sb + lanes * s_sj, mask=lane_ok, other=0.0)
    else:
        x = tl.load(scores_ptr + b * s_sb + lanes * s_sj, mask=lane_ok, other=0.0)
        lq = _row_log_softmax(x.to(tl.float32), lane_ok)
    f_logp = tl.full([CAP], float("-inf"), tl.float32)
    f_step = tl.zeros([CAP], tl.int32)
    f_lane = tl.zeros([CAP], tl.int32)
    f_par = tl.full([CAP], -1, tl.int32)
    f_live = tl.zeros([CAP], tl.int1)
    # Top C lanes, largest first (NaN ranks highest, as torch.topk ranks it);
    # equal values take the lower lane.
    rank = tl.where(lq != lq, float("inf"), lq)
    avail = lane_ok
    for c in tl.static_range(C):
        best = tl.max(tl.where(avail, rank, float("-inf")), axis=0)
        pick = tl.min(tl.where(avail & (rank == best), lanes, KP), axis=0)
        v = tl.sum(tl.where(lanes == pick, lq, 0.0), axis=0)
        f_logp = tl.where(slot == c, v, f_logp)
        f_lane = tl.where(slot == c, pick, f_lane)
        f_live = f_live | (slot == c)
        avail = avail & (lanes != pick)

    tl.store(par_ptr + b * s_pb, -1)
    for n in tl.static_range(N - 1):
        logp = tl.where(
            f_live, tl.where(f_logp != f_logp, -1e30, f_logp), float("-inf")
        )
        best = tl.max(logp, axis=0)
        tie = f_live & (logp == best)
        code = f_step * (K * N) + f_lane * N + (f_par + 1)
        low = tl.min(tl.where(tie, code, BIG), axis=0)
        pick = tl.min(tl.where(tie & (code == low), slot, CAP), axis=0)
        pick = tl.where(pick == CAP, 0, pick)
        at = slot == pick
        step = tl.sum(tl.where(at, f_step, 0), axis=0)
        lane = tl.sum(tl.where(at, f_lane, 0), axis=0)
        parent = tl.sum(tl.where(at, f_par, 0), axis=0)
        picked = tl.sum(tl.where(at, logp, 0.0), axis=0)
        f_live = f_live & (slot != pick)
        token = tl.load(cand_ptr + b * s_cb + step * s_cs + lane * s_ck)
        token = tl.minimum(tl.maximum(token, 0), vocab_size - 1)
        tl.store(tok_ptr + b * s_tb + (n + 1), token)
        tl.store(par_ptr + b * s_pb + (n + 1), parent + 1)
        if n < N - 2:
            nxt = tl.minimum(step + 1, S - 1)
            row = b * s_sb + nxt * s_ss + lane * s_si + lanes * s_sj
            if LOGQ:
                lq = tl.load(logq_ptr + row, mask=lane_ok, other=0.0)
            else:
                x = tl.load(scores_ptr + row, mask=lane_ok, other=0.0)
                lq = _row_log_softmax(x.to(tl.float32), lane_ok)
            has_next = step + 1 < S
            rank = tl.where(lq != lq, float("inf"), lq)
            avail = lane_ok
            for c in tl.static_range(C):
                cbest = tl.max(tl.where(avail, rank, float("-inf")), axis=0)
                cpick = tl.min(tl.where(avail & (rank == cbest), lanes, KP), axis=0)
                cv = tl.sum(tl.where(lanes == cpick, lq, 0.0), axis=0)
                at = slot == C * (n + 1) + c
                f_logp = tl.where(
                    at, tl.where(has_next, picked + cv, float("-inf")), f_logp
                )
                f_step = tl.where(at, nxt, f_step)
                f_lane = tl.where(at, cpick, f_lane)
                f_par = tl.where(at, n, f_par)
                f_live = tl.where(at, has_next, f_live)
                avail = avail & (lanes != cpick)


def build_lattice_tree_fused(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    num_nodes: int,
    children: int,
    vocab_size: int,
    out_tokens: torch.Tensor,
    out_parents: torch.Tensor,
    logq: torch.Tensor | None = None,
) -> None:
    """:func:`build_lattice_tree` in one Triton launch (one program a request).

    Same arguments and outputs. ``logq``: optional precomputed
    ``torch.log_softmax(scores.float(), -1)`` (then the comparisons see
    torch's exact values); without it each row read is normalized in the
    kernel (same formula, FP32; the summation order may differ in the last
    ulp from torch's).
    """
    bs, num_steps, k = candidate_ids.shape
    if bs == 0:
        return
    children = min(children, k)
    cap = triton.next_power_of_2(children * num_nodes)
    src = scores if logq is None else logq
    _lattice_tree_kernel[(bs,)](
        candidate_ids,
        candidate_ids.stride(0),
        candidate_ids.stride(1),
        candidate_ids.stride(2),
        scores,
        src.stride(0),
        src.stride(1),
        src.stride(2),
        src.stride(3),
        scores if logq is None else logq,
        out_tokens,
        out_tokens.stride(0),
        out_parents,
        out_parents.stride(0),
        vocab_size,
        S=num_steps,
        K=k,
        KP=triton.next_power_of_2(k),
        N=num_nodes,
        C=children,
        CAP=cap,
        LOGQ=logq is not None,
        num_warps=1,
    )
