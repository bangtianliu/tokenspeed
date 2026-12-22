# Copyright (c) 2026 LightSeek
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

from __future__ import annotations

import types

import pytest

from tokenspeed.runtime.layers.layernorm import RMSNorm
from tokenspeed.runtime.models.dflash import _takes_fused_norm


@pytest.mark.parametrize(
    ("max_rows", "rows", "weight_offset", "expected"),
    [
        (16, 1, 0.0, True),
        (16, 8, 0.0, True),
        (16, 16, 0.0, True),
        (16, 0, 0.0, False),
        (16, 17, 0.0, False),
        (16, 8, 1.0, False),
        (None, 8, 0.0, False),
    ],
)
def test_takes_fused_norm_predicate(
    max_rows: int | None,
    rows: int,
    weight_offset: float,
    expected: bool,
) -> None:
    # Real fused-norm wrapper allocates GPU buffers on init; stub exposes only max_rows on CPU.
    fused = None if max_rows is None else types.SimpleNamespace(max_rows=max_rows)
    norm = RMSNorm(hidden_size=128, eps=1e-6)
    norm.weight_offset = weight_offset
    assert _takes_fused_norm(fused, rows, norm) is expected
