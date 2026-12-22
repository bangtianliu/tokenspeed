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
from bisect import bisect_left

# The private weight ring belongs to gemv.py. Require the complete inline
# chain, since a shared caller can itself inline the same helper.
_PRIVATE_CHAINS = {
    ("tdm.py", "gemv.py"),
    ("tdm.py", "gemv.py", "attn_tail.py", "layer.py"),
    ("tdm.py", "gemv.py", "moe_pool.py", "layer.py"),
    ("tdm.py", "gemv.py", "moe_tail.py", "layer.py", "layer.py"),
    ("tdm.py", "gemv.py", "qkvg.py", "layer.py"),
    ("tdm.py", "gemv.py", "qkvg.py", "layer.py", "layer.py"),
    ("tdm.py", "gemv.py", "qkvg.py", "qkvg.py", "layer.py"),
}


def _stack(origin: str) -> tuple[tuple[str, int], ...]:
    location = origin.partition(";")[2].strip()
    frames = location.split(" @[ ")
    suffix = " ]" * (len(frames) - 1)
    if not location.endswith(suffix):
        return ()
    frames[-1] = frames[-1].removesuffix(suffix)
    if not all(re.fullmatch(r"\w+\.py:\d+:\d+", f) for f in frames):
        return ()
    return tuple((f.split(":")[0], int(f.split(":")[1])) for f in frames)


def _target(labels: dict[str, list[int]], name: str, following: int) -> int | None:
    # Inline polling loops reuse assembler-local labels (e.g. 1b, 2f).
    if name[:-1].isdigit() and name[-1] in "fb":
        positions = labels.get(name[:-1], [])
        pos = bisect_left(positions, following) - int(name[-1] == "b")
        return positions[pos] if 0 <= pos < len(positions) else None
    positions = labels.get(name, [])
    return positions[0] if len(positions) == 1 else None


def _require_barrier(
    lines: list[str], labels: dict[str, list[int]], start: int, refill: bool
) -> None:
    # LLVM throttles outstanding issues at ten. Only an immediate issue
    # identifies such a wait. Scan through the issue to a barrier or the
    # next wait (checked independently), including both paths around polls.
    first = True
    throttle = False
    pending = [(start + 1, False)]
    visited = set()
    while pending:
        index, signalled = pending.pop()
        while index < len(lines):
            text = lines[index].partition(";")[0].strip()
            index += 1
            if not text or text.startswith(".") or text.endswith(":"):
                continue
            op, *args = text.split()
            if first:
                throttle = (
                    op == "tensor_load_to_lds" and int(lines[start].split()[1], 0) == 10
                )
                first = False
            if op == "s_barrier_signal" and args == ["-1"]:
                signalled = True
                continue
            if op == "s_barrier_wait" and args == ["-1"] and signalled:
                break
            elif throttle and op in ("s_wait_tensorcnt", "s_endpgm"):
                break
            elif op == "s_branch" or (throttle and op.startswith("s_cbranch")):
                target = _target(labels, args[0], index)
                if target is not None and (throttle or target >= index):
                    if (index, signalled) in visited:
                        break
                    visited.add((index, signalled))
                    if op != "s_branch":
                        pending.append((index, signalled))
                    index = target + 1
                    continue
            elif not (
                op.startswith(
                    (
                        "ds_load",
                        "ds_read",
                        "tensor_store_from_lds",
                        "s_cbranch",
                        "s_setpc",
                        "s_swappc",
                        "s_endpgm",
                    )
                )
                or (op.startswith("ds_") and "_rtn" in op)
            ):
                continue
            elif throttle and refill and op.startswith("ds_load"):
                # EX2 reads the current slot after refilling a different slot.
                # Its wait_step and barrier are checked independently.
                break
            raise RuntimeError(
                f"TDM wait at line {start + 1} reaches line {index} without a CTA barrier"
            )
        else:
            raise RuntimeError(
                f"TDM wait at line {start + 1} reaches end without a CTA barrier"
            )


def check_tdm_read_barriers(
    amdgcn: str, *, num_warps: int, private_gemv_weights: bool
) -> None:
    """Require a CTA rendezvous after a shared tile's per-wave TDM wait.

    Pass the compiler's amdgcn including inline locations. Only the layer
    tests opt into private GEMV weights. Missing locations grant no exemption.
    Require a signal and wait before the first LDS read. Follow direct jumps and both
    sides of polling loops after issue throttles. Reject unresolved branches.
    The caller checks the load count.
    """
    if num_warps == 1:
        return
    lines = amdgcn.splitlines()
    labels = {}
    waits = []
    origin = ""
    ordered = set()
    for index, line in enumerate(lines):
        text = line.partition(";")[0].strip()
        if text.endswith(":"):
            labels.setdefault(text[:-1], []).append(index)
        elif text.startswith(".loc"):
            origin = line
        elif text.startswith("s_wait_tensorcnt"):
            stack = _stack(origin) if private_gemv_weights else ()
            names = tuple(name for name, _ in stack)
            if names in _PRIVATE_CHAINS:
                continue
            # Only the MX expert loop refills a future slot between the
            # due step's wait and its read. Match the wait two source lines
            # before the issue in the same inlined stage, never its prologue.
            expert = ("moe_experts.py", "moe_experts.py", "layer.py")
            refill = False
            if names == ("tdm.py", "mxgemv.py", *expert):
                ordered.add(stack[2:])
            elif names == ("mxgemv.py", "moe_experts.py", *expert):
                site = (("moe_experts.py", stack[2][1] - 2), *stack[3:])
                refill = site in ordered
            waits.append((index, refill))
    for index, refill in waits:
        _require_barrier(lines, labels, index, refill)
