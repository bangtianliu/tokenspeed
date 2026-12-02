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

"""gfx1250 FP32 router split-K WMMA GEMM."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    fp32_router_gemv_counters,
    fp32_router_gemv_execute,
    fp32_router_gemv_plan,
    fp32_router_gemv_process_weight,
)
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp32.router_gemv import (  # noqa: E402
    MAX_ROWS,
    gluon_fp32_router_gemv_gfx1250,
    gluon_fp32_router_gemv_num_counters_gfx1250,
    launch_gluon_fp32_router_gemv_gfx1250,
    transpose_fp32_router_weight_gfx1250,
)

MULTIPLIER = 0.17677669529663687
# Decode, verify and owned-row batches of the 8192 x 256 Muse Spark router,
# covering each row-tile bucket and ragged last tiles.
MUSE_ROWS = (1, 8, 17, 104, 513, MAX_ROWS)


def _problem(rows: int, hidden: int, columns: int, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, hidden, device="cuda", generator=generator)
    weight = torch.randn(hidden, columns, device="cuda", generator=generator)
    return x, weight


def _counters(rows: int, columns: int, hidden: int) -> torch.Tensor:
    numel = gluon_fp32_router_gemv_num_counters_gfx1250(rows, columns, hidden)
    return torch.zeros(max(numel, 1), dtype=torch.int32, device="cuda")


def _launch(x: torch.Tensor, prepared: torch.Tensor, counters: torch.Tensor):
    return launch_gluon_fp32_router_gemv_gfx1250(
        x, prepared, MULTIPLIER, counters, warm_variants=False
    )


def _tolerance(hidden: int) -> float:
    # FP32 products summed over K terms of unit variance: a few ulps of the
    # sum's scale, far below any lower-precision path (TF32 is ~1e-3 here).
    return 4e-6 * hidden**0.5


@pytest.mark.parametrize(
    ("rows", "hidden", "columns"),
    [(r, 8192, 256) for r in MUSE_ROWS]
    # Ragged N and K tails, rows shorter than one split, wider routers.
    + [(3, 1000, 100), (7, 4608, 80), (16, 300, 33), (5, 1002, 64), (37, 7168, 384)],
)
def test_router_matches_fp64_reference(rows: int, hidden: int, columns: int) -> None:
    x, weight = _problem(rows, hidden, columns, 20261202 + rows + hidden + columns)
    prepared = transpose_fp32_router_weight_gfx1250(weight)
    counters = _counters(rows, columns, hidden)
    out = _launch(x, prepared, counters)
    expected = (x.double() @ weight.double()) * MULTIPLIER
    torch.testing.assert_close(
        out.double(), expected, rtol=0, atol=_tolerance(hidden) * MULTIPLIER
    )
    # The last program of every tile rezeroes its counter, so the next call
    # reuses the buffer and sums the same partials bitwise.
    assert not counters.any()
    assert torch.equal(_launch(x, prepared, counters), out)


def test_logits_do_not_depend_on_the_batch() -> None:
    """A row's logits are bitwise the same alone or in any batch up to MAX_ROWS:
    the K splits and chunks depend only on K, so every row-tile bucket sums the
    same products in the same order."""
    hidden, columns = 8192, 256
    x, weight = _problem(MAX_ROWS, hidden, columns, 7)
    prepared = transpose_fp32_router_weight_gfx1250(weight)
    full = _launch(x, prepared, _counters(MAX_ROWS, columns, hidden))
    for rows in (1, 5, 16, 17, 300, 512, 513, 1000):
        part = _launch(
            x[:rows].contiguous(), prepared, _counters(rows, columns, hidden)
        )
        assert torch.equal(part, full[:rows]), rows


def test_batches_past_max_rows_take_scaled_matmul() -> None:
    x, weight = _problem(MAX_ROWS + 1, 8192, 256, 11)
    prepared = transpose_fp32_router_weight_gfx1250(weight)
    out = _launch(x, prepared, _counters(MAX_ROWS + 1, 256, 8192))
    expected = torch.addmm(
        torch.empty_like(out), x, prepared.T, beta=0, alpha=MULTIPLIER
    )
    assert torch.equal(out, expected)


def test_router_compiles_once_per_row_bucket() -> None:
    hidden, columns = 8192, 256
    x, weight = _problem(MAX_ROWS, hidden, columns, 17)
    prepared = transpose_fp32_router_weight_gfx1250(weight)
    for rows in (1, 17, 513):
        _launch(x[:rows].contiguous(), prepared, _counters(rows, columns, hidden))
    with assert_no_triton_compile(gluon_fp32_router_gemv_gfx1250):
        for rows in (2, 3, 9, 16, 40, 104, 160, 400, 512, 600, 1000, MAX_ROWS):
            _launch(x[:rows].contiguous(), prepared, _counters(rows, columns, hidden))


def test_warm_variants_compile_every_bucket() -> None:
    hidden, columns = 4096, 128
    x, weight = _problem(4, hidden, columns, 23)
    prepared = transpose_fp32_router_weight_gfx1250(weight)
    launch_gluon_fp32_router_gemv_gfx1250(
        x, prepared, MULTIPLIER, _counters(4, columns, hidden), warm_variants=True
    )
    with assert_no_triton_compile(gluon_fp32_router_gemv_gfx1250):
        for rows in (1, 100, 900):
            xs = torch.randn(rows, hidden, device="cuda")
            _launch(xs, prepared, _counters(rows, columns, hidden))


def test_planned_router_selects_gfx1250_and_replays_under_graph_capture() -> None:
    hidden, columns = 8192, 256
    plan = fp32_router_gemv_plan(
        hidden_size=hidden,
        output_size=columns,
        dtype=torch.float32,
        solution=None,
        batch_invariant=False,
    )
    assert plan.kernel.name == "gluon_fp32_router_gemv_gfx1250"
    x, weight = _problem(160, hidden, columns, 13)
    prepared = fp32_router_gemv_process_weight(plan, weight)
    counters = fp32_router_gemv_counters(columns, x.device)
    sizes = (1, 8, 24, 104, 160)
    inputs = {rows: x[:rows].clone() for rows in sizes}
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for rows in sizes:
            fp32_router_gemv_execute(
                plan, inputs[rows], prepared, MULTIPLIER, counters, False
            )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outs = {
            rows: fp32_router_gemv_execute(
                plan, inputs[rows], prepared, MULTIPLIER, counters, False
            )
            for rows in sizes
        }
    for _ in range(2):
        for rows in sizes:
            inputs[rows].normal_()
        graph.replay()
        torch.cuda.synchronize()
        for rows in sizes:
            expected = (inputs[rows].double() @ weight.double()) * MULTIPLIER
            torch.testing.assert_close(
                outs[rows].double(),
                expected,
                rtol=0,
                atol=_tolerance(hidden) * MULTIPLIER,
            )
