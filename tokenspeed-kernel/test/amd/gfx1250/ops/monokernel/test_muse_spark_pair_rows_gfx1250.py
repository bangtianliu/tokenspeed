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
"""Tagged BF16 inputs to gfx1250 Muse Spark projections."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import launch_tag  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import gemv, mailbox  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import layer  # noqa: E402

# A prime stride rotates the stale positions across lanes, rows and K tiles.
CASES = gl.constexpr(251)


@aggregate
class _FirstRead:
    """Give the real retry loop one deterministic snapshot per CTA."""

    mb: mailbox.Mailbox
    plan: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, mb):
        self.mb = mb
        self.plan = mb.plan

    @gluon.jit
    def row_offset(self, row):
        return self.mb.row_offset(row)

    @gluon.jit
    def poll(self, region: gl.constexpr, index):
        (word,) = self.mb.load_pairs((region,), (index,))
        # Both signs differ on a reload. Each pair needs a retry in just one CTA.
        stale = index % CASES == gl.program_id(0)
        first = word ^ 0x80008000 ^ (stale.to(gl.int64) << 32)
        (payload,) = self.mb.poll_preloaded((region,), (index,), (first,))
        return payload


@gluon.jit
def _read_rows(
    scratch,
    tag,
    dst,
    PLAN: gl.constexpr,
    REGION: gl.constexpr,
    TILES: gl.constexpr,
    START: gl.constexpr,
):
    mb = mailbox.Mailbox(scratch, gl.load(tag), PLAN, None)
    buf = gemv.row_buffer(128, TILES)
    gemv.store_pair_rows(buf, _FirstRead(mb), REGION, 2 * START)
    gl.barrier()
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [8, 1], [1, 0])
    row = gl.arange(0, TILES * 16, gl.SliceLayout(1, layout))
    col = gl.arange(0, 128, gl.SliceLayout(0, layout))
    offset = (gl.program_id(0) * TILES * 16 + row[:, None]) * 128 + col[None, :]
    gl.store(dst + offset, buf.load(layout))


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("full", [False, True])
def test_projection_pair_retries(world: int, full: bool):
    _check_pair_retries(world, full, "z", 1 if full else 4)


@pytest.mark.parametrize("world", [4, 8])
def test_next_input_pair_retries(world: int):
    _check_pair_retries(world, False, "anx", 8)


def _check_pair_retries(world: int, full: bool, region: str, parts: int):
    plan = layer.layer_plan(
        world=world,
        rows=8,
        chain=8,
        full=full,
        experts_bf16=False,
        proj_in=True,
        proj_out=True,
    )
    pairs = dict(plan.regions)[region]
    width = pairs // parts
    tiles = width // 64
    start = pairs - width
    tag = launch_tag(5, 3)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    # Distinct, finite, positive BF16 values in both halves of every pair.
    bits = torch.arange(8 * width * 2, dtype=torch.int32).view(8, width, 2) + 0x3000
    words = bits[:, :, 0].long() | (bits[:, :, 1].long() << 16)
    index = torch.arange(8)[:, None] * plan.row_pairs + start + torch.arange(width)
    scratch[plan.offset(region) + index.cuda()] = (words | (tag << 32)).cuda()
    dst = torch.full(
        (int(CASES), tiles, 16, 128), torch.nan, dtype=torch.bfloat16, device="cuda"
    )
    _read_rows[(int(CASES),)](
        scratch,
        torch.tensor([tag], dtype=torch.int32, device="cuda"),
        dst,
        plan.key,
        region,
        tiles,
        start,
        num_warps=8,
        **extern_compile_options(),
    )
    retry = index % int(CASES) == torch.arange(int(CASES))[:, None, None]
    expected = torch.where(retry[..., None], bits, bits - 32768).short()
    got = dst.cpu().view(torch.int16)
    assert torch.equal(got[:, :, :8].transpose(1, 2).reshape_as(expected), expected)
    assert not got[:, :, 8:].any()
