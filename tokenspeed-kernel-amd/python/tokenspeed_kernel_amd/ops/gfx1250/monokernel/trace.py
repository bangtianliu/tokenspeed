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

"""Per-wave event timestamps inside a gfx1250 (wave32) monokernel.

The gfx950 module (``ops/gfx950/monokernel/trace.py``) with gfx12 clock and
LDS instructions.

A kernel profiler sees one launch. This module shows where the time goes
inside the launch: when each wave of each CTA starts a stage, finishes
polling, and finishes computing. Stamps are the realtime clock
(``s_sendmsg_rtn_b64`` ``MSG_RTN_GET_REALTIME``, a constant 100 MHz clock
shared by all CUs), so CTAs on different XCDs line up on one
timeline.

A stamp must not perturb what it measures, so stamps go to an LDS buffer
(``ds_store_b64``, which ``dscnt`` counts), not to global memory. At the end of the kernel,
:func:`flush` copies the LDS buffer to the trace buffer once.

The trace buffer is ``int64 [grid, EVENTS, num_warps]``. 0 means "not
reached". Instrumentation compiles away when the kernel's trace buffer is the
constexpr ``None``.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon

EVENTS = gl.constexpr(128)  # 4 points of up to 32 stages
# The points of a stage that each of its tasks stamps (Mailbox.stamp).
START = gl.constexpr(0)  # the task starts
READY = gl.constexpr(1)  # the task polled its inputs
COMPUTED = gl.constexpr(2)  # the task computed its result
END = gl.constexpr(3)  # the task published its outputs
TICK_NS = 10  # realtime clock period


@gluon.constexpr_function
def disabled(buf):
    """Whether ``buf`` is the "no trace" ``None`` (plain or constexpr)."""
    return buf is None or (isinstance(buf, gl.constexpr) and buf.value is None)


@gluon.jit
def now():
    """Wave-uniform realtime clock value."""
    # asm: an intrinsic would come through the extern library, which every
    # kernel that polls a flag would then have to link (see gfx950 trace).
    return gl.inline_asm(
        "s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\ns_wait_kmcnt 0x0",
        "=s",
        [],
        gl.int64,
        is_pure=False,
    )


@gluon.constexpr_function
def _table_layout(num_warps):
    return gl.BlockedLayout([1, 1], [32, 1], [1, num_warps], [0, 1])


@gluon.jit
def allocate(buf):
    """The CTA's zeroed LDS stamp table, or None when ``buf`` is None."""
    if disabled(buf):
        table = gl.constexpr(None)
    else:
        flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        table = gl.allocate_shared_memory(gl.int64, [EVENTS, gl.num_warps()], flat)
        layout: gl.constexpr = _table_layout(gl.num_warps())
        table.store(gl.zeros([EVENTS, gl.num_warps()], gl.int64, layout))
        gl.barrier()
    return table


@gluon.constexpr_function
def _stamp_asm(outputs, inputs):
    (stamp_v,), (address,), (stamp_s,) = outputs
    (base,), (offset,) = inputs
    # Every lane of the wave writes the wave's stamp to the wave's slot. The
    # compiler pads wait states for its own instructions only: an SGPR input
    # written just before the asm (e.g. by a v_readlane_b32 spill restore)
    # needs a gap before a VALU reads it; the clock message's own wait
    # provides it.
    return "\n".join(
        [
            f"s_sendmsg_rtn_b64 {stamp_s}, sendmsg(MSG_RTN_GET_REALTIME)",
            f"v_add_nc_u32 {address}, {base}, {offset}",
            "s_wait_kmcnt 0x0",
            f"v_mov_b64 {stamp_v}, {stamp_s}",
            # gfx1250 does not interlock the LDS store's read of VGPRs the
            # VALU just wrote.
            "s_wait_alu depctr_va_vdst(0)",
            f"ds_store_b64 {address}, {stamp_v}",
            # Nor its later read of them: the store may take its address and
            # data after the asm returns, and the compiler reuses both
            # outputs at once. While TDM loads land the store waits, the
            # overwritten address sends the stamp into another LDS buffer
            # (an ex1 weight ring), so wait for the store to complete.
            "s_wait_dscnt 0x0",
        ]
    )


@gluon.jit
def stamp(table, event: gl.constexpr):
    """Record this wave's time of ``event`` in the CTA's LDS stamp table."""
    if not disabled(table):
        lanes: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
        i = gl.arange(0, 32 * gl.num_warps(), lanes)
        offset = (event * gl.num_warps() + i // 32) * 8
        # asm: the clock read and its LDS store in this order, uncounted by
        # vmcnt; Gluon has no clock op, and its LDS store may be reordered.
        gl.inline_asm(
            _stamp_asm,
            "=&v,=&v,=&s,s,v",
            [table, offset],
            [offset.type.with_element_ty(gl.int64), offset.type, gl.int64],
            is_pure=False,
        )


@gluon.jit
def flush(table, buf):
    """Copy the CTA's stamps to ``buf``. Call it once, at the end of the kernel."""
    if not disabled(table):
        gl.barrier()
        layout: gl.constexpr = _table_layout(gl.num_warps())
        e = gl.arange(0, EVENTS, gl.SliceLayout(1, layout))
        w = gl.arange(0, gl.num_warps(), gl.SliceLayout(0, layout))
        slot = (gl.program_id(0) * EVENTS + e[:, None]) * gl.num_warps() + w[None, :]
        gl.store(buf + slot, table.load(layout))


__all__ = ["EVENTS", "TICK_NS", "allocate", "disabled", "flush", "now", "stamp"]
