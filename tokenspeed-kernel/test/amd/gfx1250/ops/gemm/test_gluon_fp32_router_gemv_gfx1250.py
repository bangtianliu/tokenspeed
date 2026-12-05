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
    fp32_router_gemv_execute_sigmoid_topk,
    fp32_router_gemv_plan,
    fp32_router_gemv_process_weight,
    fp32_router_gemv_sigmoid_topk_supported,
)
from tokenspeed_kernel.ops.moe import moe_topk  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp32.router_gemv import (  # noqa: E402
    MAX_ROWS,
    gluon_fp32_router_gemv_gfx1250,
    gluon_fp32_router_gemv_reduce_gfx1250,
    gluon_fp32_router_gemv_reduce_sigmoid_topk_gfx1250,
    gluon_fp32_router_gemv_tdm_gfx1250,
    launch_gluon_fp32_router_gemv_gfx1250,
    launch_gluon_fp32_router_gemv_sigmoid_topk_gfx1250,
    supports_gluon_fp32_router_gemv_sigmoid_topk_gfx1250,
    transpose_fp32_router_weight_gfx1250,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe.sigmoid_bias_topk import (  # noqa: E402
    launch_gluon_sigmoid_bias_topk_route_gfx1250,
)

MULTIPLIER = 0.17677669529663687
# Decode, verify and owned-row batches of the 8192 x 256 Muse Spark router,
# covering each row-tile bucket and ragged last tiles.
MUSE_ROWS = (1, 8, 17, 48, 64, 104, 513, MAX_ROWS)


def _problem(rows: int, hidden: int, columns: int, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, hidden, device="cuda", generator=generator)
    weight = torch.randn(hidden, columns, device="cuda", generator=generator)
    return x, weight


KERNELS = (
    gluon_fp32_router_gemv_gfx1250,
    gluon_fp32_router_gemv_tdm_gfx1250,
    gluon_fp32_router_gemv_reduce_gfx1250,
)


def _launch(x: torch.Tensor, prepared: torch.Tensor):
    return launch_gluon_fp32_router_gemv_gfx1250(
        x, prepared, MULTIPLIER, warm_variants=False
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
    out = _launch(x, prepared)
    expected = (x.double() @ weight.double()) * MULTIPLIER
    torch.testing.assert_close(
        out.double(), expected, rtol=0, atol=_tolerance(hidden) * MULTIPLIER
    )
    assert torch.equal(_launch(x, prepared), out)


def test_logits_do_not_depend_on_the_batch() -> None:
    """A row's logits are bitwise the same alone or in any batch up to MAX_ROWS:
    the K splits and chunks depend only on K, so every row-tile bucket sums the
    same products in the same order."""
    hidden, columns = 8192, 256
    x, weight = _problem(MAX_ROWS, hidden, columns, 7)
    prepared = transpose_fp32_router_weight_gfx1250(weight)
    full = _launch(x, prepared)
    for rows in (1, 5, 16, 17, 48, 49, 64, 65, 300, 512, 513, 1000):
        part = _launch(x[:rows].contiguous(), prepared)
        assert torch.equal(part, full[:rows]), rows


def test_prefill_chunks_run_in_slices_and_match_decode_rows() -> None:
    """Batches past MAX_ROWS run MAX_ROWS-row slices: every row matches the
    FP64 reference and is bitwise the row a one-row call returns."""
    rows, hidden, columns = 2 * MAX_ROWS + 37, 8192, 256
    x, weight = _problem(rows, hidden, columns, 11)
    prepared = transpose_fp32_router_weight_gfx1250(weight)
    out = _launch(x, prepared)
    expected = (x.double() @ weight.double()) * MULTIPLIER
    torch.testing.assert_close(
        out.double(), expected, rtol=0, atol=_tolerance(hidden) * MULTIPLIER
    )
    for row in (0, MAX_ROWS - 1, MAX_ROWS, 2 * MAX_ROWS, rows - 1):
        alone = _launch(x[row : row + 1].contiguous(), prepared)
        assert torch.equal(alone, out[row : row + 1]), row


def test_router_compiles_once_per_row_bucket() -> None:
    hidden, columns = 8192, 256
    x, weight = _problem(MAX_ROWS, hidden, columns, 17)
    prepared = transpose_fp32_router_weight_gfx1250(weight)
    for rows in (1, 49, 65, 513):
        _launch(x[:rows].contiguous(), prepared)
    with assert_no_triton_compile(*KERNELS):
        for rows in (
            2,
            3,
            9,
            16,
            40,
            48,
            60,
            64,
            104,
            160,
            400,
            512,
            600,
            1000,
            MAX_ROWS,
        ):
            _launch(x[:rows].contiguous(), prepared)


def test_warm_variants_compile_every_bucket() -> None:
    hidden, columns = 4096, 128
    x, weight = _problem(4, hidden, columns, 23)
    prepared = transpose_fp32_router_weight_gfx1250(weight)
    launch_gluon_fp32_router_gemv_gfx1250(x, prepared, MULTIPLIER, warm_variants=True)
    with assert_no_triton_compile(*KERNELS):
        for rows in (1, 100, 900):
            xs = torch.randn(rows, hidden, device="cuda")
            _launch(xs, prepared)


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


ROUTE_SCALE = 2.5


def _fused(x, prepared, bias, topk, normalize):
    return launch_gluon_fp32_router_gemv_sigmoid_topk_gfx1250(
        x, prepared, MULTIPLIER, bias, topk, ROUTE_SCALE, normalize, warm_variants=False
    )


def _separate(x, prepared, bias, topk, normalize):
    logits = _launch(x, prepared)
    weights, ids = launch_gluon_sigmoid_bias_topk_route_gfx1250(
        router_logits=logits,
        correction_bias=bias,
        topk=topk,
        routed_scaling_factor=ROUTE_SCALE,
        normalize_topk_weights=normalize,
    )
    return logits, weights, ids


@pytest.mark.parametrize(
    ("rows", "hidden", "columns", "topk", "normalize"),
    [(r, 8192, 256, 8, True) for r in (1, 8, 16, 17, 32, 64, 104, 513, MAX_ROWS)]
    # Unnormalized weights, ragged experts and K, top-16 of a wider router.
    + [(24, 8192, 256, 8, False), (7, 4608, 80, 6, True), (37, 7168, 384, 16, True)],
)
def test_fused_topk_is_bitwise_the_separate_launches(
    rows: int, hidden: int, columns: int, topk: int, normalize: bool
) -> None:
    """The fused reduce returns the GEMM's logits and the separate top-k's ids
    and weights bit for bit."""
    x, weight = _problem(rows, hidden, columns, 31 + rows + columns)
    prepared = transpose_fp32_router_weight_gfx1250(weight)
    bias = 0.05 * torch.randn(columns, device="cuda")
    fused = _fused(x, prepared, bias, topk, normalize)
    separate = _separate(x, prepared, bias, topk, normalize)
    for name, got, want in zip(("logits", "weights", "ids"), fused, separate):
        assert torch.equal(got, want), name


def test_fused_topk_ties_take_the_lowest_expert() -> None:
    """Rows of zeros give every expert the same score: the selection takes the
    lowest ids, with a zero bias as with an equal one."""
    rows, hidden, columns, topk = 9, 8192, 256, 8
    x = torch.zeros(rows, hidden, device="cuda")
    prepared = transpose_fp32_router_weight_gfx1250(
        torch.randn(hidden, columns, device="cuda")
    )
    bias = torch.zeros(columns, device="cuda")
    logits, weights, ids = _fused(x, prepared, bias, topk, True)
    assert torch.equal(logits, torch.zeros_like(logits))
    expected = torch.arange(topk, dtype=torch.int32, device="cuda").expand(rows, -1)
    assert torch.equal(ids, expected)
    torch.testing.assert_close(
        weights, torch.full_like(weights, ROUTE_SCALE / topk), rtol=0, atol=0
    )


def test_fused_topk_supports_split_k_routers_up_to_max_rows() -> None:
    assert supports_gluon_fp32_router_gemv_sigmoid_topk_gfx1250(64, 8192, 256, 8)
    assert supports_gluon_fp32_router_gemv_sigmoid_topk_gfx1250(MAX_ROWS, 8192, 256, 8)
    assert not supports_gluon_fp32_router_gemv_sigmoid_topk_gfx1250(
        MAX_ROWS + 1, 8192, 256, 8
    )
    # K of one split leaves no partials for the selection to reduce.
    assert not supports_gluon_fp32_router_gemv_sigmoid_topk_gfx1250(8, 256, 256, 8)
    assert not supports_gluon_fp32_router_gemv_sigmoid_topk_gfx1250(8, 8192, 256, 17)
    with pytest.raises(ValueError, match="does not serve"):
        x = torch.zeros(4, 256, device="cuda")
        _fused(
            x,
            torch.zeros(256, 256, device="cuda"),
            torch.zeros(256, device="cuda"),
            8,
            True,
        )


def test_fused_topk_compiles_once_per_row_bucket() -> None:
    hidden, columns, topk = 8192, 256, 8
    x, weight = _problem(MAX_ROWS, hidden, columns, 41)
    prepared = transpose_fp32_router_weight_gfx1250(weight)
    bias = torch.zeros(columns, device="cuda")
    launch_gluon_fp32_router_gemv_sigmoid_topk_gfx1250(
        x[:4].contiguous(),
        prepared,
        MULTIPLIER,
        bias,
        topk,
        ROUTE_SCALE,
        True,
        warm_variants=True,
    )
    kernels = (*KERNELS, gluon_fp32_router_gemv_reduce_sigmoid_topk_gfx1250)
    with assert_no_triton_compile(*kernels):
        for rows in (1, 2, 8, 16, 17, 33, 48, 49, 64, 65, 104, 512, 513, MAX_ROWS):
            _fused(x[:rows].contiguous(), prepared, bias, topk, True)


def test_planned_router_topk_matches_router_and_moe_topk_under_graph_capture() -> None:
    """Through the public APIs, the fused pair stands in for the planned router
    followed by ``moe_topk`` sigmoid routing, bit for bit, in graph replays."""
    hidden, columns, topk = 8192, 256, 8
    plan = fp32_router_gemv_plan(
        hidden_size=hidden,
        output_size=columns,
        dtype=torch.float32,
        solution=None,
        batch_invariant=False,
    )
    x, weight = _problem(64, hidden, columns, 43)
    prepared = fp32_router_gemv_process_weight(plan, weight)
    counters = fp32_router_gemv_counters(columns, x.device)
    bias = 0.05 * torch.randn(columns, device="cuda")
    sizes = (1, 8, 16, 24, 32, 64)
    assert all(
        fp32_router_gemv_sigmoid_topk_supported(plan, x[:rows], bias, topk)
        for rows in sizes
    )
    assert not fp32_router_gemv_sigmoid_topk_supported(plan, x[:8], bias.double(), topk)

    def separate(rows_in):
        logits = fp32_router_gemv_execute(
            plan, rows_in, prepared, MULTIPLIER, counters, False
        )
        weights, ids = moe_topk(
            router_logits=logits,
            top_k=topk,
            score_function="sigmoid",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=ROUTE_SCALE,
            correction_bias=bias,
        )
        return logits, weights, ids

    inputs = {rows: x[:rows].clone() for rows in sizes}
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for rows in sizes:
            fp32_router_gemv_execute_sigmoid_topk(
                plan, inputs[rows], prepared, MULTIPLIER, bias, topk, ROUTE_SCALE, True
            )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outs = {
            rows: fp32_router_gemv_execute_sigmoid_topk(
                plan, inputs[rows], prepared, MULTIPLIER, bias, topk, ROUTE_SCALE, True
            )
            for rows in sizes
        }
    for _ in range(2):
        for rows in sizes:
            inputs[rows].normal_()
        graph.replay()
        torch.cuda.synchronize()
        for rows in sizes:
            for name, got, want in zip(
                ("logits", "weights", "ids"), outs[rows], separate(inputs[rows])
            ):
                assert torch.equal(got, want), (rows, name)
