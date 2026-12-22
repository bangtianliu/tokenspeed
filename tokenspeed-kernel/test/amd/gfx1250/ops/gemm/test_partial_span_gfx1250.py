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

"""Check the dense partial allocation limit without reserving GPU memory."""

import pytest
import torch
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import _alloc_split_k_partial


@pytest.mark.parametrize("split_k, rows", [(1, 64), (2, 32), (8, 8)])
def test_partial_limit_includes_every_split(split_k, rows):
    device = torch.device("meta")
    cols = (1 << 31) // (split_k * rows * 4)
    partial = _alloc_split_k_partial(split_k, rows, 1, cols - 256, device)
    assert partial.shape == (split_k, rows, cols - 256)
    assert partial.dtype == torch.float32
    for n in (cols, cols + 256):
        with pytest.raises(ValueError, match="FP32 partial span"):
            _alloc_split_k_partial(split_k, rows, 1, n, device)


def test_grouped_partial_uses_rebased_pointer_and_full_row_stride():
    device = torch.device("meta")
    # The whole allocation reaches 2 GiB, but each group's last store fits.
    partial = _alloc_split_k_partial(2, 32, 2, 1 << 22, device)
    assert partial.nbytes == 1 << 31
    with pytest.raises(ValueError, match="FP32 partial span"):
        _alloc_split_k_partial(2, 32, 2, (1 << 22) + (1 << 16), device)
