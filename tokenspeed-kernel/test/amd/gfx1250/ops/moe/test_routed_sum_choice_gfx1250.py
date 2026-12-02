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
"""gfx1250 choice between the one-launch and two-launch routed RMSNorm sums."""

import pytest
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from tokenspeed_kernel.ops.moe._triton.routed_norm import _routed_sum_single_pass


@pytest.mark.parametrize(
    "tokens,block,has_map,single",
    [
        # Muse's 4096-wide routes: one launch at decode and prefill sizes.
        (8, 4096, False, True),
        (8192, 4096, False, True),
        (8, 4096, True, True),
        # Wider complete routes: two launches until 32 tokens.
        (8, 8192, False, False),
        (16, 8192, False, False),
        (32, 8192, False, True),
        (8, 8192, True, True),
        # One program cannot hold a 16384-wide route in registers.
        (8192, 16384, False, False),
    ],
)
def test_routed_sum_launch_choice(tokens, block, has_map, single):
    assert _routed_sum_single_pass(tokens, block, has_map) == single
