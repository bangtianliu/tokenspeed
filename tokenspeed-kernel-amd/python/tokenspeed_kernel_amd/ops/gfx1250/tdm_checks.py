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

"""Compiled-code checks for shared TDM rings on gfx1250."""

import re

# Only the BF16 GEMV's own call to tensor_wait consumes wave-private
# weights. Its inlined call stack contains gemv.py twice. A caller in
# mxgemv.py or bfgemv.py also uses tensor_wait but shares its tiles.
_PRIVATE_WEIGHT = re.compile(r";\s*gemv\.py:\d+:\d+\s+@\[ gemv\.py:")


def _require_barrier(
    lines: list[str], labels: dict[str, int], start: int, count: int
) -> None:
    signalled = False
    first = True
    index = start + 1
    while index < len(lines):
        text = lines[index].partition(";")[0].strip()
        index += 1
        if not text or text.startswith(".") or text.endswith(":"):
            continue
        op, *args = text.split()
        # LLVM emits a ten-outstanding throttle immediately before another
        # TDM issue. A real consumption wait can also have a count of ten.
        if first and count == 10 and op == "tensor_load_to_lds":
            return
        first = False
        if op == "s_barrier_signal" and args == ["-1"]:
            signalled = True
        elif op == "s_barrier_wait" and args == ["-1"] and signalled:
            return
        elif op == "s_branch":
            # Short and long prologues can jump to one common barrier.
            target = labels.get(args[0])
            if target is None or target < index:
                break
            index = target + 1
        elif op.startswith(("ds_load", "s_cbranch", "s_setpc", "s_swappc", "s_endpgm")):
            break
    raise RuntimeError(
        f"TDM wait at line {start + 1} reaches line {index} without a CTA barrier"
    )


def check_tdm_read_barriers(
    amdgcn: str, *, num_warps: int, private_gemv_weights: bool
) -> None:
    """Require a CTA rendezvous after a shared tile's per-wave TDM wait.

    Pass the compiler's amdgcn including inline locations. Only the layer
    tests opt into private GEMV weights. Missing locations grant no exemption.
    Require a signal and wait before the first LDS read. Follow direct forward
    jumps and reject ambiguous control flow. The caller checks the load count.
    """
    if num_warps == 1:
        return
    lines = amdgcn.splitlines()
    labels = {}
    waits = []
    origin = ""
    for index, line in enumerate(lines):
        text = line.partition(";")[0].strip()
        if text.endswith(":"):
            labels[text[:-1]] = index
        elif text.startswith(".loc"):
            origin = line
        elif text.startswith("s_wait_tensorcnt"):
            if private_gemv_weights and _PRIVATE_WEIGHT.search(origin):
                continue
            waits.append((index, int(text.split()[1], 0)))
    for index, count in waits:
        _require_barrier(lines, labels, index, count)
