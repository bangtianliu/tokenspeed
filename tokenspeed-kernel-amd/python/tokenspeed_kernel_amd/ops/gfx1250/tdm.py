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
"""Exact waits shared by gfx1250 TDM rings."""

from tokenspeed_kernel_amd._triton import gl, gluon


@gluon.constexpr_function
def _tensor_wait_asm(n):
    return f"s_wait_tensorcnt {int(n)}\ns_mov_b32 $0, 0"


@gluon.jit
def tensor_wait(N: gl.constexpr):
    """Wait until at most ``N`` of this wave's TDM operations are in flight,
    exactly so: TENSORcnt counts them down in issue order, so ``N`` is the
    count issued after the awaited one (more issued in between only makes
    the wait longer, never short).

    ``tdm.async_wait`` is not exact: the update-async-wait-count pass
    recounts its operand from the TDM operations it finds on every path to
    the wait, and finds too few, down to 0, when they were issued in another
    block (a prefetch in an earlier stage's ``if``) or in a loop with a
    runtime trip count and a conditional issue (a stream's last steps issue
    nothing). Each step then waited for every load in flight, so a stream
    ran its steps in series (~1 us a step whatever the tile size or ring
    depth)."""
    gl.inline_asm(_tensor_wait_asm(N), "=s", [], gl.int32, is_pure=False)
