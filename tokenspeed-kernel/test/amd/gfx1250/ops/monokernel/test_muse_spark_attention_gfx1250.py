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

"""Muse Spark attention stages (head, attn, merge) of one gfx1250 rank (TP4,
and TP8 full layers), for one decode row or the chained rows of a
speculative verify."""

from __future__ import annotations

from dataclasses import dataclass

import muse_spark_reference as ref
import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from monokernel_testing import fill, payloads  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    Stage,
    launch_tag,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import mailbox  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import (  # noqa: E402
    attention,
    dims,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import (  # noqa: E402
    qkvg as qkvg_stage,
)

WORLD = 4
HEAD, HEADS, KV_HEADS, GROUP, PAGE = 64, 32, 4, 8, 64
K_ROW, V_ROW, GATE_ROW, QKVG = 2048, 2304, 2560, 4608
SLIDING, FULL = attention.SLIDING_SPLITS, attention.full_splits(WORLD)


@dataclass(frozen=True)
class _Shape:
    """A rank's attention shapes at group size ``world``: its q and KV heads,
    and where k, v and the gate start in a row of the qkvg projection."""

    world: int
    heads: int
    kv_heads: int
    k_row: int
    v_row: int
    gate_row: int
    qkvg: int


def _shape(world: int) -> _Shape:
    return _Shape(
        world,
        dims.q_heads_of(world),
        dims.kv_heads_of(world),
        dims.k_row_of(world),
        dims.v_row_of(world),
        dims.gate_row_of(world),
        dims.qkvg_of(world),
    )


# A full layer's hand-off launch runs a gate weight stream before attention
# on these CTAs (layer_plan): the gate at TP4, its second halves (gatec, 32
# tasks) at TP8.
_LATE_GATE = {4: Stage("gate", 64, 192), 8: Stage("gate", 32, 192)}
# Where layer.layer_plan places a one-request TP8 full layer's gatec: the
# grid's last CTAs. _LATE_GATE's 192 at TP8 is a 16-row launch's whole gate.
_LATE_GATE_LAST = {8: Stage("gate", 32, 224)}


@gluon.jit
def attention_kernel(
    scratch,
    step,
    seq_len,
    slot,
    table,
    table_stride,
    k_cache,
    v_cache,
    cos_sin,
    PLAN: gl.constexpr,
    SPLITS: gl.constexpr,
    WINDOW: gl.constexpr,
    ROPE: gl.constexpr,
    PAIR_MERGE: gl.constexpr,
    tree_mask=None,
):
    """``PAIR_MERGE``: a CTA's merge rounds in pairs as the layer runs them
    (``merge_pair_stage``, plans of more merge tasks than CTAs), else one
    ``merge_stage`` a round."""
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None)
    task, active = schedule.stage_task(PLAN, "head")
    if active:
        attention.head_stage(
            mb,
            task,
            seq_len,
            slot,
            k_cache,
            v_cache,
            cos_sin,
            None,
            ROPE,
            False,
            "head",
        )
    G: gl.constexpr = schedule.grid(PLAN)
    attn_task, attn_rounds = schedule.stage_rounds(PLAN, "attn")
    for i in range(attn_rounds):
        attention.attn_stage(
            mb,
            attn_task + i * G,
            seq_len,
            table,
            table_stride,
            k_cache,
            v_cache,
            cos_sin,
            None,
            ROPE,
            False,
            SPLITS,
            WINDOW,
            "attn",
            tree_mask,
        )
    merge_task, merge_rounds = schedule.stage_rounds(PLAN, "merge")
    if PAIR_MERGE:
        for i in range(0, merge_rounds - 1, 2):
            attention.merge_pair_stage(
                mb, merge_task + i * G, merge_task + (i + 1) * G, SPLITS, "merge"
            )
        if merge_rounds % 2 == 1:
            attention.merge_stage(
                mb, merge_task + (merge_rounds - 1) * G, SPLITS, "merge"
            )
    else:
        for i in range(merge_rounds):
            attention.merge_stage(mb, merge_task + i * G, SPLITS, "merge")


def _plan(
    splits: int, rows: int, chain: int, late_gate: bool | str, world: int
) -> Plan:
    """``late_gate``: a gate stage before attention on the CTAs a full
    layer's launch places it (:data:`_LATE_GATE`, or with ``"last"``
    :data:`_LATE_GATE_LAST`; the kernel does not run it; attention gives the
    splits on those CTAs fewer pages)."""
    if late_gate == "last":
        late = (_LATE_GATE_LAST[world],)
    else:
        late = (_LATE_GATE[world],) if late_gate else ()
    return Plan(
        grid=256,
        world=world,
        stages=late
        + attention.stages(
            {"head": 0, "attn": 0, "merge": 0}, splits, rows, chain, True, world
        ),
        regions=qkvg_stage.regions(world) + attention.regions(splits, world),
        rows=rows,
        chain=chain,
        external=("qkvg", "gate"),
    )


def tree_depths(parents: list[int]) -> list[int]:
    """Each node's depth (the root's 0) of a tree given by its parents (root
    first, ``-1``; a parent before its child)."""
    depth = []
    for p in parents:
        depth.append(0 if p < 0 else depth[p] + 1)
    return depth


def tree_masks(parents: list[int]) -> list[int]:
    """Each node's ancestor-or-self bitmask (``TreeSpec.mask_buf``'s)."""
    masks = []
    for t, p in enumerate(parents):
        masks.append((1 << t) | (0 if p < 0 else masks[p]))
    return masks


def _attention_z(
    qkvg, k_cache, v_cache, table, length, window, cs, shape, parents=None
):
    """``ref.attention_z`` of a rank of ``shape``: the gated head-norm output
    of the rows of one request (``qkvg [rows, shape.qkvg]``), its exact value
    and error bound, and the rows' K and V ``[rows, shape.kv_heads, 64]``.
    ``parents``: the rows are the
    nodes of a token tree (row ``t`` at ``length - 1 + depth(t)``, seeing
    its ancestors and itself), else a chain."""
    rope = window != 0
    kv_dtype = k_cache.dtype
    rows = qkvg.shape[0]
    L0 = length - 1
    if parents is None:
        parents = list(range(-1, rows - 1))
    depth = tree_depths(parents)
    masks = tree_masks(parents)
    k = torch.stack(
        [
            ref.norm_rope(
                qkvg[t, shape.k_row : shape.v_row].view(shape.kv_heads, HEAD),
                1.0,
                cs[depth[t]],
                rope,
                kv_dtype,
            )
            for t in range(rows)
        ]
    )
    v = qkvg[:, shape.v_row : shape.gate_row].view(rows, shape.kv_heads, HEAD)
    v = v.to(kv_dtype)
    first = max(0, L0 - window + 1) if window else 0
    cached = torch.arange(first, L0)
    cached_slots = table[cached // PAGE].long() * PAGE + cached % PAGE
    keys, values = k_cache[cached_slots].float(), v_cache[cached_slots].float()
    z_exact = torch.empty(rows, shape.heads, HEAD)
    z_error = torch.empty(rows, shape.heads, HEAD)
    for t in range(rows):
        q = ref.norm_rope(
            qkvg[t, : shape.k_row].view(shape.heads, HEAD),
            5.473006248474121,
            cs[depth[t]],
            rope,
            torch.bfloat16,
        )
        gate = qkvg[t, shape.gate_row :].view(shape.heads, HEAD)
        gate = torch.sigmoid(gate.double())
        seen = max(0, L0 + depth[t] - window + 1 - first) if window else 0
        own = [u for u in range(rows) if masks[t] >> u & 1]
        for kv in range(shape.kv_heads):
            heads = slice(kv * GROUP, (kv + 1) * GROUP)
            a, da = ref.verify_attention(
                q[heads],
                q[heads],
                keys[seen:, kv],
                values[seen:, kv],
                k[own, kv].float(),
                v[own, kv].float(),
                HEAD**-0.5,
            )
            exact = a / torch.sqrt(a.pow(2).mean(-1, keepdim=True) + 1e-5)
            z_exact[t, heads] = (exact * gate[heads]).float()
            da = da + 2**-8 * (a.abs() + da)
            inv = torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-5)
            rms_da = da.pow(2).mean(-1, keepdim=True).sqrt()
            dz = (da + exact.abs() * rms_da) * inv * gate[heads]
            dz = dz + 2**-8 * (exact.abs() * gate[heads] + dz)
            z_error[t, heads] = dz.float()
    return k, v, z_exact.reshape(rows, -1), z_error.reshape(rows, -1)


_LENGTHS = [
    (6, 2048, SLIDING),
    (3000, 2048, SLIDING),
    # Fewer keys than one page: only split 0 has cached keys, and the last
    # split, which takes the launch's tokens, has none.
    (6, 0, FULL),
    (3000, 0, FULL),
    (9000, 0, FULL),
    # At TP4 these cover two pages per split and a wrap of the page ring.
    (5000, 0, FULL),
    (40000, 0, FULL),
]
_LAUNCHES = (((1, 1), (8, 2)), ((1, 2), (8, 1)))
# Launches of several requests at the sliding layer's fewer splits a
# request (attention.sliding_splits): 8 rows of 4-token requests, 8 of 2,
# 16 of 4 (rows a request, requests).
_SLIDING_LAUNCHES = ((4, 2), (2, 4), (4, 4))


def _attention_cases() -> list:
    cases = []
    for i, (length, window, splits) in enumerate(_LENGTHS):
        for d, (kv_dtype, name) in enumerate(
            ((torch.bfloat16, "bf16"), (torch.float8_e4m3fn, "fp8"))
        ):
            extra = _SLIDING_LAUNCHES if window and length > PAGE else ()
            for rows, requests in _LAUNCHES[(i + d) % 2] + extra:
                if window:
                    # The splits the layer gives a launch of these requests.
                    splits = attention.sliding_splits(rows * requests, rows)
                cases.append(
                    pytest.param(
                        length,
                        window,
                        splits,
                        rows,
                        requests,
                        kv_dtype,
                        id=f"{length}-{window}-{splits}-{rows}-{requests}-{name}",
                    )
                )
    return cases


@pytest.mark.parametrize(
    "length, window, splits, rows, requests, kv_dtype", _attention_cases()
)
def test_attention_matches_the_regular_path_math(
    length, window, splits, rows, requests, kv_dtype
):
    """``requests`` requests of ``rows`` tokens each in one launch: each
    attends its own cache (its length and page table) and takes its own
    tokens' keys from the projection."""
    _check_attention(
        length,
        window,
        splits,
        rows,
        requests,
        kv_dtype,
        page_base=0,
        position_base=0,
        world=WORLD,
        pair_merge=True,
    )


@pytest.mark.parametrize(
    "length, window, splits, kv_dtype",
    [
        (32768, 0, FULL, torch.bfloat16),
        (131072, 0, FULL, torch.float8_e4m3fn),
        (131072, 2048, SLIDING, torch.float8_e4m3fn),
    ],
)
def test_a_long_context_attends_its_full_pages_unmasked(
    length, window, splits, kv_dtype
):
    """Long contexts: most of a split's pages are seen in full by every row
    and take the unmasked fixed-reference step, summed over thousands of
    pages a split (a full layer) or right past the window's start (a sliding
    one)."""
    _check_attention(
        length,
        window,
        splits,
        8,
        1,
        kv_dtype,
        page_base=0,
        position_base=0,
        world=WORLD,
        pair_merge=True,
    )


@pytest.mark.parametrize(
    "length, window, splits, rows, requests, kv_dtype",
    [
        (3000, 2048, SLIDING, 8, 2, torch.bfloat16),
        (3000, 0, FULL, 8, 2, torch.float8_e4m3fn),
        (131072, 2048, SLIDING, 16, 1, torch.float8_e4m3fn),
        (40000, 0, FULL, 5, 2, torch.bfloat16),
        (40000, 0, FULL, 12, 2, torch.bfloat16),
    ],
)
def test_two_merge_rounds_loaded_ahead_merge_as_one_a_round(
    length, window, splits, rows, requests, kv_dtype
):
    """Past 8 rows the merge's tasks outnumber the CTAs: a CTA loads both
    of its rounds before merging either (merge_pair_stage). Every head's z
    is the same bits as merging one round at a time. 10 rows: some CTAs
    have one round, some two; 24 rows: two or three (a pair, then one)."""
    outs = []
    for pair_merge in (False, True):
        out = {}
        _check_attention(
            length, window, splits, rows, requests, kv_dtype, 0, 0,
            out=out, world=WORLD, pair_merge=pair_merge,
        )  # fmt: skip
        outs.append(out["z"])
    assert torch.equal(outs[0], outs[1])


# The first page whose first element lies past 2^31 elements of a cache.
FAR_PAGE = (1 << 31) // (PAGE * KV_HEADS * HEAD) + 1


@pytest.mark.parametrize(
    "length, rows, kv_dtype",
    [
        # The late splits' share rounds to no page: the last split, which
        # takes the launch's own tokens, has no cached key.
        (40000, 8, torch.bfloat16),
        (131072, 8, torch.float8_e4m3fn),
        (131072, 16, torch.float8_e4m3fn),
    ],
)
def test_splits_behind_a_gate_stage_take_fewer_pages(length, rows, kv_dtype):
    """A full layer's launch that runs a gate stage first on CTAs 192 ..
    255: the splits on those CTAs take fewer pages, the others more, and
    together they still attend every key once."""
    _check_attention(
        length,
        0,
        FULL,
        rows,
        1,
        kv_dtype,
        page_base=0,
        position_base=0,
        late_gate=True,
        world=WORLD,
        pair_merge=True,
    )


@pytest.mark.parametrize(
    "length, rows, late_gate, kv_dtype",
    [
        # The hand-off launch: 32 of the 256 splits start behind gatec and
        # take fewer pages (_late_splits); one pass, the pipelined ring.
        (131072, 8, True, torch.float8_e4m3fn),
        (40000, 8, True, torch.bfloat16),
        # Gatec on the grid's last CTAs (layer.layer_plan): the last 16
        # splits of both KV heads start late and shed fewer pages.
        (131072, 8, "last", torch.float8_e4m3fn),
        (40000, 8, "last", torch.bfloat16),
        # One row (no hand-off): every split on time, the ring unpipelined.
        (131072, 1, False, torch.float8_e4m3fn),
        # Two passes of 16 rows.
        (131072, 16, False, torch.float8_e4m3fn),
    ],
)
def test_tp8_full_attention_fills_the_grid(length, rows, late_gate, kv_dtype):
    """A TP8 rank's full layer: 128 splits of its 2 KV heads take all 256
    CTAs (attention.full_splits), each split's pages through the full
    layer's deeper ring, and the merge sums 128 partials a head."""
    _check_attention(
        length,
        0,
        attention.full_splits(8),
        rows,
        1,
        kv_dtype,
        page_base=0,
        position_base=0,
        late_gate=late_gate,
        world=8,
        pair_merge=True,
    )


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("rows", [5, 12])
def test_splits_of_many_pages_attend_in_two_key_halves(rows, kv_dtype):
    """A full layer's launch whose splits hold many pages: each page goes
    through two wave groups, one per 32-key half, whose sums add after the
    loop, in one pass (5 rows) or two (12). Two requests of different
    lengths, so their last pages are partly filled."""
    _check_attention(
        40000,
        0,
        FULL,
        rows,
        2,
        kv_dtype,
        page_base=0,
        position_base=0,
        world=WORLD,
        pair_merge=True,
    )


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "length, window, splits", [(3000, 2048, SLIDING), (3000, 0, FULL)]
)
def test_a_16_token_request_attends_in_two_passes(length, window, splits, kv_dtype):
    """A request of 16 tokens (128 WMMA rows of (row, head)) runs its
    softmax in two passes of 64 rows over each page."""
    _check_attention(
        length,
        window,
        splits,
        16,
        1,
        kv_dtype,
        page_base=0,
        position_base=0,
        world=WORLD,
        pair_merge=True,
    )


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "length,window,splits", [(3000, 2048, SLIDING), (9000, 0, FULL)]
)
def test_attention_reaches_pages_past_2_31_cache_elements(
    length, window, splits, kv_dtype
):
    """Every page of the launch starts past 2^31 elements of the cache, so a
    page or slot offset computed in int32 reads and writes the wrong place."""
    _check_attention(
        length,
        window,
        splits,
        8,
        2,
        kv_dtype,
        page_base=FAR_PAGE,
        position_base=0,
        world=WORLD,
        pair_merge=True,
    )


# The first position whose RoPE row lies past 2^31 elements of the table.
FAR_POSITION = (1 << 31) // HEAD


def test_sliding_attention_reaches_rope_rows_past_2_31_elements():
    _check_attention(
        3000,
        2048,
        SLIDING,
        8,
        2,
        torch.bfloat16,
        page_base=0,
        position_base=FAR_POSITION,
        world=WORLD,
        pair_merge=True,
    )


def _check_attention(
    length,
    window,
    splits,
    rows,
    requests,
    kv_dtype,
    page_base,
    position_base,
    trees=None,
    out=None,
    late_gate=False,
    qkvg_override=None,
    poison_unused=False,
    *,
    world,
    pair_merge,
):
    """One launch of ``requests`` requests of ``rows`` tokens against the
    regular path's math; the cache's pages are numbered from ``page_base``.
    The requests' positions start at ``position_base`` (a multiple of
    ``PAGE``). ``trees``: each request's tree parents (a tree verify with
    ancestor masks; ``[]`` passes the chain's masks), else chained rows.
    ``out``: a dict that receives the launch's z payloads, written K and V
    rows, and the inputs of a reference tree verify. ``pair_merge``: merge
    two rounds as the layer does past 256 merge tasks (``attention_kernel``).
    ``world``: the rank's group size, its heads and projection rows."""
    shape = _shape(world)
    assert position_base % PAGE == 0
    assert position_base == 0 or (window and length >= window)
    rope = window != 0
    g = torch.Generator().manual_seed(length + window)
    lengths = [position_base + length + 37 * b for b in range(requests)]
    ends = [n + rows - 1 for n in lengths]
    skip = position_base // PAGE
    used = [(e + PAGE - 1) // PAGE - skip for e in ends]
    pages = sum(used) + 3
    perm = torch.randperm(pages, generator=g) + 1
    tables, at = [], 0
    for u in used:
        live = perm[at : at + u].to(torch.int32)
        tables.append(torch.cat([torch.zeros(skip, dtype=torch.int32), live]))
        at += u
    width = skip + max(used)
    table = torch.zeros(requests, width, dtype=torch.int32)
    for b, t in enumerate(tables):
        table[b, : len(t)] = t
    k_cache = torch.randn(pages + 2, PAGE, shape.kv_heads, HEAD, generator=g)
    k_cache = k_cache.to(kv_dtype)
    v_cache = torch.randn(pages + 2, PAGE, shape.kv_heads, HEAD, generator=g)
    v_cache = v_cache.to(kv_dtype)
    # The cache slots past every request's keys hold NaN: the kernel loads
    # whole pages and must not let a masked key's value reach the sum.
    for b in range(requests):
        tail = torch.arange(lengths[b] - 1, (used[b] + skip) * PAGE)
        pg = tables[b][tail // PAGE].long()
        k_cache[pg, tail % PAGE] = float("nan")
        v_cache[pg, tail % PAGE] = float("nan")
    if poison_unused:
        # Poison page 0, every unallocated page, and every page wholly before
        # the sliding window with NaN in both K and V. In the partial page at
        # the window's start, attention.py masks pre-window scores to -inf
        # (weights = 0) but zeroes values only past L0; real caches hold finite
        # values there, so 0 * NaN would poison the WMMA. Put NaN in K and a
        # large finite value (448, exact in FP8 E4M3 and BF16) in V so any
        # unmasked pre-window weight still fails the check.
        live_pages = set(int(p) for t in tables for p in t[skip:].tolist())
        for pg_idx in range(k_cache.shape[0]):
            if pg_idx not in live_pages:
                k_cache[pg_idx] = float("nan")
                v_cache[pg_idx] = float("nan")
        if window:
            for b in range(requests):
                first = max(lengths[b] - 1 - window + 1, position_base)
                first_page = first // PAGE
                if first_page > skip:
                    before = tables[b][skip:first_page].long()
                    k_cache[before] = float("nan")
                    v_cache[before] = float("nan")
                if first > first_page * PAGE:
                    head_pg = int(tables[b][first_page])
                    head_slots = torch.arange(0, first - first_page * PAGE)
                    k_cache[head_pg, head_slots] = float("nan")
                    v_cache[head_pg, head_slots] = 448.0
    R = requests * rows
    if qkvg_override is None:
        qkvg = torch.randn(R, shape.qkvg, generator=g).to(torch.bfloat16)
    else:
        qkvg = qkvg_override
    cs = ref.rope_rows(position_base, max(ends) + 1 - position_base)
    # A verify writes row t's KV at the window's slot L0 + t; a tree row
    # sits at position L0 + depth(t) (its seq_len, RoPE and window).
    window_at = torch.cat([torch.arange(n - 1, n - 1 + rows) for n in lengths])
    parents = None
    if trees is not None:
        parents = [t if t else list(range(-1, rows - 1)) for t in trees]
        positions = torch.cat(
            [n - 1 + torch.tensor(tree_depths(p)) for n, p in zip(lengths, parents)]
        )
        masks = torch.tensor(
            [m for p in parents for m in tree_masks(p)], dtype=torch.int64
        )
    else:
        positions = window_at
    slots = torch.cat(
        [
            tables[b][window_at[b * rows : (b + 1) * rows] // PAGE].long() * PAGE
            + window_at[b * rows : (b + 1) * rows] % PAGE
            for b in range(requests)
        ]
    )

    plan = _plan(splits, R, rows, late_gate, world)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    step = 5
    tag = launch_tag(step, 0)
    # The projection's four K quarters: a quarter of the value each (exact),
    # so their FP32 sum is the BF16 value.
    for row in range(R):
        for region, part in (
            ("qkvg", qkvg[row, : shape.gate_row]),
            ("gate", qkvg[row, shape.gate_row :]),
        ):
            q = (part.float() / 4).view(torch.int32)
            fill(scratch, plan, region, torch.cat([q, q, q, q]).cuda(), tag, row=row)
    kc, vc = (_placed_at(c, page_base) for c in (k_cache, v_cache))
    attention_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, device="cuda"),
        (positions + 1).to(torch.int32).cuda(),
        (slots + page_base * PAGE).to(torch.int32).cuda(),
        (table + page_base * (table != 0)).to(torch.int32).cuda(),
        width,
        kc,
        vc,
        _placed_at(cs, position_base),
        plan.key,
        splits,
        window,
        rope,
        pair_merge and plan.stage("merge").tasks > plan.grid,
        num_warps=dims.NUM_WARPS,
        **({} if trees is None else {"tree_mask": masks.cuda()}),
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    if out is not None:
        out["z"] = torch.stack(
            [
                payloads(
                    scratch, plan, "z", shape.heads * HEAD // 2, tag, row=row
                ).cpu()
                for row in range(R)
            ]
        )
        out["k"] = kc.view(-1, shape.kv_heads, HEAD)[slots + page_base * PAGE].cpu()
        out["v"] = vc.view(-1, shape.kv_heads, HEAD)[slots + page_base * PAGE].cpu()
        out["lse"] = (
            scratch[plan.offset("lse") :]
            .view(torch.float32)
            .as_strided((R, splits, shape.heads), (2 * plan.row_pairs, shape.heads, 1))
            .contiguous()
            .cpu()
        )
        out["part"] = (
            scratch[plan.offset("part") :]
            .view(torch.float32)
            .as_strided(
                (R, splits, shape.heads, HEAD),
                (2 * plan.row_pairs, shape.heads * HEAD, HEAD, 1),
            )
            .contiguous()
            .cpu()
        )
        out.update(
            qkvg=qkvg,
            kc=kc,
            vc=vc,
            table=(table + page_base * (table != 0)).to(torch.int32),
            lengths=lengths,
            positions=positions,
            cs=cs,
            masks=None if trees is None else masks,
        )

    for b in range(requests):
        k, v, z_exact, z_error = _attention_z(
            qkvg[b * rows : (b + 1) * rows],
            k_cache.view(-1, shape.kv_heads, HEAD),
            v_cache.view(-1, shape.kv_heads, HEAD),
            tables[b],
            lengths[b],
            window,
            cs[lengths[b] - 1 - position_base :],
            shape,
            None if parents is None else parents[b],
        )
        for t in range(rows):
            row = b * rows + t
            got = payloads(scratch, plan, "z", shape.heads * HEAD // 2, tag, row=row)
            err = (got.view(torch.bfloat16).cpu().float() - z_exact[t]).abs()
            assert torch.all(err <= z_error[t]), float((err / z_error[t]).max())
            slot = slots[row] + page_base * PAGE
            got_k = kc.view(-1, shape.kv_heads, HEAD)[slot].cpu()
            got_v = vc.view(-1, shape.kv_heads, HEAD)[slot].cpu()
            step_k = 2**-7 if kv_dtype == torch.bfloat16 else 2**-3
            torch.testing.assert_close(
                got_k.float(), k[t].float(), rtol=step_k, atol=1e-2
            )
            assert torch.equal(got_v.view(torch.uint8), v[t].view(torch.uint8))


def _placed_at(t: torch.Tensor, first: int) -> torch.Tensor:
    """``t``'s rows on the device as rows from ``first`` on of a tensor that
    large; the rows below stay unwritten."""
    if not first:
        return t.clone().cuda()
    out = torch.empty((first + t.shape[0], *t.shape[1:]), dtype=t.dtype, device="cuda")
    out[first:] = t.cuda()
    return out


# DFlash2 tree verify (``attn_stage(tree_mask=...)``): 8-node token trees,
# root first, each parent before its children.
TREES = {
    "branch": [-1, 0, 0, 1, 1, 2, 3, 5],
    "star": [-1, 0, 0, 0, 0, 0, 0, 0],
    "lattice": [-1, 0, 1, 1, 2, 3, 5, 4],
}
_TREE_LAUNCHES = ((8, 1), (8, 2))


def _tree_cases() -> list:
    cases = []
    for length, window, splits in _LENGTHS:
        for kv_dtype, name in ((torch.bfloat16, "bf16"), (torch.float8_e4m3fn, "fp8")):
            for rows, requests in _TREE_LAUNCHES:
                cases.append(
                    pytest.param(
                        length,
                        window,
                        splits,
                        rows,
                        requests,
                        kv_dtype,
                        id=f"{length}-{window}-{splits}-{rows}-{requests}-{name}",
                    )
                )
    return cases


@pytest.mark.parametrize("tree", list(TREES))
@pytest.mark.parametrize(
    "length, window, splits, rows, requests, kv_dtype", _tree_cases()
)
def test_tree_attention_matches_the_math(
    tree, length, window, splits, rows, requests, kv_dtype
):
    """Each request's rows are the nodes of a token tree: a row rotates by its
    depth, its window starts at its own position, and it sees the launch's
    tokens of its ancestors and itself. Two requests take different trees."""
    names = list(TREES)
    trees = [
        TREES[names[(names.index(tree) + b) % len(names)]] for b in range(requests)
    ]
    _check_attention(
        length,
        window,
        splits,
        rows,
        requests,
        kv_dtype,
        page_base=0,
        position_base=0,
        trees=trees,
        world=WORLD,
        pair_merge=True,
    )


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "length, window, splits", [(3000, 2048, SLIDING), (9000, 0, FULL), (6, 0, FULL)]
)
def test_chain_shaped_tree_is_the_chain_bit_for_bit(length, window, splits, kv_dtype):
    """A tree launch given the chain's masks and positions writes the chain
    launch's z and K / V bits exactly (graph warmup and chain control run
    the tree binary on chains)."""
    chain, tree = {}, {}
    _check_attention(
        length,
        window,
        splits,
        8,
        2,
        kv_dtype,
        0,
        0,
        trees=None,
        out=chain,
        world=WORLD,
        pair_merge=True,
    )
    _check_attention(
        length,
        window,
        splits,
        8,
        2,
        kv_dtype,
        0,
        0,
        trees=[[], []],
        out=tree,
        world=WORLD,
        pair_merge=True,
    )
    assert torch.equal(chain["z"], tree["z"])
    assert torch.equal(chain["k"].view(torch.uint8), tree["k"].view(torch.uint8))
    assert torch.equal(chain["v"].view(torch.uint8), tree["v"].view(torch.uint8))


def _regular_tree_verify():
    """The regular path's portable tree verify kernel
    (``tree_verify_attention.tree_verify_paged_attention``, the
    ``TOKENSPEED_DFLASH_TREE_NATIVE=0`` path), loaded from the file that
    ``MT1_TREE_VERIFY_PY`` names; None when it is not set."""
    import importlib.util
    import os

    path = os.environ.get("MT1_TREE_VERIFY_PY")
    if not path:
        return None
    spec = importlib.util.spec_from_file_location("mt1_tree_verify", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.tree_verify_paged_attention


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "length, window, splits",
    [(3000, 2048, SLIDING), (2100, 2048, SLIDING), (3000, 0, FULL)],
)
def test_tree_matches_the_regular_tree_verify_kernel(length, window, splits, kv_dtype):
    """The same tree verify through the regular path's tree kernel: its
    attention over the cache the launch wrote (the window keys at their
    slots), then the gated head norm, agrees with the launch's z."""
    verify = _regular_tree_verify()
    if verify is None:
        pytest.skip(
            "MT1_TREE_VERIFY_PY (regular-path tree_verify_attention.py) not set"
        )
    rows, requests = 8, 2
    out = {}
    _check_attention(
        length,
        window,
        splits,
        rows,
        requests,
        kv_dtype,
        0,
        0,
        trees=[TREES["branch"], TREES["lattice"]],
        out=out,
        world=WORLD,
        pair_merge=True,
    )
    rope = window != 0
    qkvg, cs = out["qkvg"], out["cs"]
    lengths, positions = out["lengths"], out["positions"]
    q = torch.stack(
        [
            ref.norm_rope(
                qkvg[r, :K_ROW].view(HEADS, HEAD),
                5.473006248474121,
                cs[int(positions[r])],
                rope,
                torch.bfloat16,
            )
            for r in range(rows * requests)
        ]
    ).cuda()
    seq_lens = torch.tensor([n - 1 + rows for n in lengths], dtype=torch.int32)
    a = (
        verify(
            q,
            out["kc"],
            out["vc"],
            out["table"].cuda(),
            seq_lens.cuda(),
            out["masks"].cuda(),
            rows,
            HEAD**-0.5,
            window_left=window - 1 if window else -1,
            out_dtype=torch.bfloat16,
        )
        .float()
        .cpu()
    )
    gate = torch.sigmoid(qkvg[:, GATE_ROW:].float().view(-1, HEADS, HEAD))
    z = a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-5) * gate
    got = out["z"].view(torch.bfloat16).float().view(-1, HEADS, HEAD)
    # Two BF16 roundings of the attention (the kernels' own orders and
    # softmax precisions) then the norm: a few BF16 steps of |z|.
    torch.testing.assert_close(got, z, rtol=2**-5, atol=2**-6)


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "length, window, splits", [(3000, 2048, SLIDING), (3000, 0, FULL)]
)
def test_a_16_node_tree_attends_in_two_passes(length, window, splits, kv_dtype):
    """A 16-node tree (one request, 128 WMMA rows): both softmax passes take
    their rows' depths and ancestor masks."""
    parents = [-1, 0, 0, 1, 1, 2, 3, 5, 4, 8, 6, 9, 9, 10, 12, 14]
    _check_attention(
        length,
        window,
        splits,
        16,
        1,
        kv_dtype,
        0,
        0,
        trees=[parents],
        world=WORLD,
        pair_merge=True,
    )


def _current_split_cases() -> list:
    cases = []
    for window, splits, world, kind in (
        (2048, SLIDING, WORLD, "sliding"),
        (0, FULL, WORLD, "full"),
    ):
        for prefix in (0, 1, 63, 64, 65, 2047, 2048, 2049, 4098):
            cases.append(
                pytest.param(
                    prefix,
                    window,
                    splits,
                    8,
                    world,
                    id=f"{kind}-p{prefix}-r8",
                )
            )
        for rows in (1, 2, 16):
            for prefix in (0, 65, 2049):
                cases.append(
                    pytest.param(
                        prefix,
                        window,
                        splits,
                        rows,
                        world,
                        id=f"{kind}-p{prefix}-r{rows}",
                    )
                )
    for prefix in (0, 2049, 4098):
        cases.append(
            pytest.param(
                prefix,
                0,
                attention.full_splits(8),
                8,
                8,
                id=f"tp8-full-p{prefix}-r8",
            )
        )
    return cases


@pytest.mark.parametrize("prefix, window, splits, rows, world", _current_split_cases())
def test_only_the_last_split_attends_current_rows(prefix, window, splits, rows, world):
    """Only the last split attends the launch's current rows; every other
    split attends only its assigned cached pages (staying empty with lse=-inf
    and part=0 when it has none, and invariant to the current rows' K and V)."""
    length = prefix + 1
    out1: dict = {}
    _check_attention(
        length,
        window,
        splits,
        rows,
        1,
        torch.float8_e4m3fn,
        0,
        0,
        out=out1,
        world=world,
        pair_merge=True,
    )
    first = max(prefix - window + 1, 0) if window else 0
    page_lo = first // PAGE
    page_hi = (prefix + PAGE - 1) // PAGE
    per = (page_hi - page_lo + splits - 1) // splits
    for s in range(splits - 1):
        p0 = page_lo + s * per
        p1 = min(p0 + per, page_hi)
        if p0 >= p1:
            assert torch.isneginf(out1["lse"][:, s, :]).all()
            assert (out1["part"][:, s, :, :] == 0).all()
    assert torch.isfinite(out1["lse"][:, -1, :]).all()

    if prefix in (0, 65, 2049, 4098):
        shape = _shape(world)
        qkvg2 = out1["qkvg"].clone()
        qkvg2[:, shape.k_row : shape.gate_row] = (
            -qkvg2[:, shape.k_row : shape.gate_row] - 1.0
        )
        out2: dict = {}
        _check_attention(
            length,
            window,
            splits,
            rows,
            1,
            torch.float8_e4m3fn,
            0,
            0,
            out=out2,
            qkvg_override=qkvg2,
            world=world,
            pair_merge=True,
        )
        assert torch.equal(out1["part"][:, :-1], out2["part"][:, :-1])
        assert torch.equal(
            out1["lse"][:, :-1].view(torch.int32),
            out2["lse"][:, :-1].view(torch.int32),
        )
        assert not torch.equal(out1["part"][:, -1], out2["part"][:, -1])


def _tp8_short_split_cases() -> list:
    """TP8 full-attention (128 splits, 8 rows, FP8 KV) prefixes covering
    every split width 1..9 pages (aligned and partial tail) on both the
    served ``late_gate='last'`` plan (16 late splits shedding 8 pages) and
    uniform splits (``late_gate=False``)."""
    cases = []
    # Served late_gate="last": split 127 (last split, attends current rows)
    # gets exact width k in 1..9 (early splits get k + 8).
    for k in range(1, 10):
        for d, tag in ((0, "aligned"), (-1, "partial")):
            cached = (128 * k + 896) * PAGE + d
            cases.append(
                pytest.param(
                    cached,
                    "last",
                    id=f"last-split127-k{k}-{tag}",
                )
            )
    # Served late_gate="last": non-last splits get exact width k in 1..9
    # while late splits (including split 127) are empty (0 cached pages).
    for k, pages in enumerate((1, 128, 255, 384, 510, 636, 763, 896, 1008), 1):
        for d, tag in ((0, "aligned"), (-1, "partial")):
            cached = pages * PAGE + d
            cases.append(
                pytest.param(
                    cached,
                    "last",
                    id=f"last-nonlast-k{k}-{tag}",
                )
            )
    # Uniform 128 splits (late_gate=False): every split gets width k in 1..9
    # with a partial tail on split 127.
    for k in range(1, 10):
        cached = 128 * k * PAGE - 1
        cases.append(
            pytest.param(
                cached,
                False,
                id=f"uniform-k{k}-partial",
            )
        )
    return cases


@pytest.mark.parametrize("cached, late_gate", _tp8_short_split_cases())
def test_tp8_full_attention_short_splits_cover_1_to_9_pages(cached, late_gate):
    """D2 (pipelined FP8 KV ring, BATCH_MIN_PAGES=8) and skipcur across
    every split width 1..9 pages at TP8 (128 splits, 8 rows), both aligned
    and with a NaN-padded partial tail page."""
    out: dict = {}
    _check_attention(
        cached + 1,
        0,
        attention.full_splits(8),
        8,
        1,
        torch.float8_e4m3fn,
        page_base=0,
        position_base=0,
        out=out,
        late_gate=late_gate,
        world=8,
        pair_merge=True,
    )
    splits = attention.full_splits(8)
    page_hi = (cached + PAGE - 1) // PAGE
    if late_gate == "last":
        late, shed = 16, 8
        early = splits - late
        per_early = (page_hi + late * shed + splits - 1) // splits
        per_late = max(per_early - shed, 0)
        for s in range(splits - 1):
            p0 = (
                s * per_early
                if s < early
                else early * per_early + (s - early) * per_late
            )
            p1 = min(p0 + (per_early if s < early else per_late), page_hi)
            if p0 >= p1:
                assert torch.isneginf(out["lse"][:, s, :]).all()
                assert (out["part"][:, s, :, :] == 0).all()
    assert torch.isfinite(out["lse"][:, -1, :]).all()


def _resident_sliding_cases() -> list:
    """Sliding-window prefixes that produce 0-, 1-, and 2-page splits at TP4
    and TP8 (32 splits, window=2048, MAX_PAGES=33 <= 32*2)."""
    cases = []
    for world, tag in ((WORLD, "tp4"), (8, "tp8")):
        # prefix=0 -> all 0-page; 65 -> 1/0-page; 2048 -> 1-page aligned;
        # 2049 -> 33 pages across 32 splits -> 2-, 1-, and 0-page splits.
        for prefix, label in (
            (0, "0page"),
            (65, "1and0page"),
            (2048, "1page"),
            (2049, "2and1and0page"),
            (2049 + 3 * PAGE, "page-lo-3-2and1and0page"),
        ):
            cases.append(
                pytest.param(
                    prefix, 2048, SLIDING, world, id=f"{tag}-p{prefix}-{label}"
                )
            )
    return cases


@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 8, 16])
@pytest.mark.parametrize("prefix, window, splits, world", _resident_sliding_cases())
def test_resident_sliding_skips_refill_with_poisoned_unread_slots(
    prefix, window, splits, world, rows, kv_dtype
):
    """Single-pass resident sliding attention (rows=1, 8) and the two-pass
    fallback (rows=16) match exact attention across 0-, 1-, and 2-page splits
    when all unread cache pages and out-of-window slots are NaN-poisoned."""
    out: dict = {}
    _check_attention(
        prefix + 1,
        window,
        splits,
        rows,
        1,
        kv_dtype,
        page_base=0,
        position_base=0,
        out=out,
        poison_unused=True,
        world=world,
        pair_merge=True,
    )
    first = max(prefix - window + 1, 0)
    page_lo = first // PAGE
    page_hi = (prefix + PAGE - 1) // PAGE
    per = (page_hi - page_lo + splits - 1) // splits
    for s in range(splits - 1):
        p0 = page_lo + s * per
        p1 = min(p0 + per, page_hi)
        if p0 >= p1:
            assert torch.isneginf(out["lse"][:, s, :]).all()
            assert (out["part"][:, s, :, :] == 0).all()
    assert torch.isfinite(out["lse"][:, -1, :]).all()
