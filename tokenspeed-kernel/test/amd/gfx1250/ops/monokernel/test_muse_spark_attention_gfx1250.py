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

"""Muse Spark attention stages (head, attn, merge) of one gfx1250 TP4 rank,
for one decode row or the chained rows of a speculative verify."""

from __future__ import annotations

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

HEAD, HEADS, KV_HEADS, GROUP, PAGE = 64, 32, 4, 8, 64
K_ROW, V_ROW, GATE_ROW, QKVG = 2048, 2304, 2560, 4608
SLIDING, FULL = attention.SLIDING_SPLITS, attention.FULL_SPLITS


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
):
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
        )
    merge_task, merge_rounds = schedule.stage_rounds(PLAN, "merge")
    for i in range(merge_rounds):
        attention.merge_stage(mb, merge_task + i * G, SPLITS, "merge")


def _plan(splits: int, rows: int, chain: int) -> Plan:
    return Plan(
        grid=256,
        stages=attention.stages(
            {"head": 0, "attn": 0, "merge": 0}, splits, rows, chain, True
        ),
        regions=qkvg_stage.REGIONS + attention.regions(splits),
        rows=rows,
        chain=chain,
        external=("qkvg", "gate"),
    )


def _attention_z(qkvg, k_cache, v_cache, table, length, window, cs):
    """``ref.attention_z`` at TP4: the gated head-norm output of the rows of
    one request (``qkvg [rows, 4608]``), its exact value and error bound,
    and the rows' K and V ``[rows, 4, 64]``."""
    rope = window != 0
    kv_dtype = k_cache.dtype
    rows = qkvg.shape[0]
    L0 = length - 1
    k = torch.stack(
        [
            ref.norm_rope(
                qkvg[t, K_ROW:V_ROW].view(KV_HEADS, HEAD), 1.0, cs[t], rope, kv_dtype
            )
            for t in range(rows)
        ]
    )
    v = qkvg[:, V_ROW:GATE_ROW].view(rows, KV_HEADS, HEAD).to(kv_dtype)
    first = max(0, L0 - window + 1) if window else 0
    cached = torch.arange(first, L0)
    cached_slots = table[cached // PAGE].long() * PAGE + cached % PAGE
    keys, values = k_cache[cached_slots].float(), v_cache[cached_slots].float()
    z_exact = torch.empty(rows, HEADS, HEAD)
    z_error = torch.empty(rows, HEADS, HEAD)
    for t in range(rows):
        q = ref.norm_rope(
            qkvg[t, :K_ROW].view(HEADS, HEAD),
            5.473006248474121,
            cs[t],
            rope,
            torch.bfloat16,
        )
        gate = torch.sigmoid(qkvg[t, GATE_ROW:].view(HEADS, HEAD).double())
        seen = max(0, L0 + t - window + 1 - first) if window else 0
        for kv in range(KV_HEADS):
            heads = slice(kv * GROUP, (kv + 1) * GROUP)
            a, da = ref.verify_attention(
                q[heads],
                q[heads],
                keys[seen:, kv],
                values[seen:, kv],
                k[: t + 1, kv].float(),
                v[: t + 1, kv].float(),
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
    # A full split steps two pages at a time: 9000 keys give 3 pages a split
    # (the last step pads one page), 5000 give 2 (whole steps), and 40000
    # give 10 (five steps, the page ring wrapping).
    (9000, 0, FULL),
    (5000, 0, FULL),
    (40000, 0, FULL),
]
_LAUNCHES = (((1, 1), (8, 2)), ((1, 2), (8, 1)))


def _attention_cases() -> list:
    cases = []
    for i, (length, window, splits) in enumerate(_LENGTHS):
        for d, (kv_dtype, name) in enumerate(
            ((torch.bfloat16, "bf16"), (torch.float8_e4m3fn, "fp8"))
        ):
            for rows, requests in _LAUNCHES[(i + d) % 2]:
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
        length, window, splits, rows, requests, kv_dtype, page_base=0, position_base=0
    )


# The first page whose first element lies past 2^31 elements of a cache.
FAR_PAGE = (1 << 31) // (PAGE * KV_HEADS * HEAD) + 1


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
        length, window, splits, 8, 2, kv_dtype, page_base=FAR_PAGE, position_base=0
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
    )


def _check_attention(
    length, window, splits, rows, requests, kv_dtype, page_base, position_base
):
    """One launch of ``requests`` requests of ``rows`` tokens against the
    regular path's math; the cache's pages are numbered from ``page_base``.
    The requests' positions start at ``position_base`` (a multiple of
    ``PAGE``)."""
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
    k_cache = torch.randn(pages + 2, PAGE, KV_HEADS, HEAD, generator=g).to(kv_dtype)
    v_cache = torch.randn(pages + 2, PAGE, KV_HEADS, HEAD, generator=g).to(kv_dtype)
    # The cache slots past every request's keys hold NaN: the kernel loads
    # whole pages and must not let a masked key's value reach the sum.
    for b in range(requests):
        tail = torch.arange(lengths[b] - 1, (used[b] + skip) * PAGE)
        pg = tables[b][tail // PAGE].long()
        k_cache[pg, tail % PAGE] = float("nan")
        v_cache[pg, tail % PAGE] = float("nan")
    R = requests * rows
    qkvg = torch.randn(R, QKVG, generator=g).to(torch.bfloat16)
    cs = ref.rope_rows(position_base, max(ends) + 1 - position_base)
    positions = torch.cat([torch.arange(n - 1, n - 1 + rows) for n in lengths])
    slots = torch.cat(
        [
            tables[b][positions[b * rows : (b + 1) * rows] // PAGE].long() * PAGE
            + positions[b * rows : (b + 1) * rows] % PAGE
            for b in range(requests)
        ]
    )

    plan = _plan(splits, R, rows)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    step = 5
    tag = launch_tag(step, 0)
    # The projection's four K quarters: a quarter of the value each (exact),
    # so their FP32 sum is the BF16 value.
    for row in range(R):
        for region, part in (
            ("qkvg", qkvg[row, :GATE_ROW]),
            ("gate", qkvg[row, GATE_ROW:]),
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
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()

    for b in range(requests):
        k, v, z_exact, z_error = _attention_z(
            qkvg[b * rows : (b + 1) * rows],
            k_cache.view(-1, KV_HEADS, HEAD),
            v_cache.view(-1, KV_HEADS, HEAD),
            tables[b],
            lengths[b],
            window,
            cs[lengths[b] - 1 - position_base :],
        )
        for t in range(rows):
            row = b * rows + t
            got = payloads(scratch, plan, "z", HEADS * HEAD // 2, tag, row=row)
            err = (got.view(torch.bfloat16).cpu().float() - z_exact[t]).abs()
            assert torch.all(err <= z_error[t]), float((err / z_error[t]).max())
            slot = slots[row] + page_base * PAGE
            got_k = kc.view(-1, KV_HEADS, HEAD)[slot].cpu()
            got_v = vc.view(-1, KV_HEADS, HEAD)[slot].cpu()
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
