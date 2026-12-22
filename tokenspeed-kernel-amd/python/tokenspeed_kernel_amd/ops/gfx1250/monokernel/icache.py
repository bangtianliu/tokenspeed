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

"""Instruction prefetch for the fused layer kernel.

A CTA of the fused kernel can reach 60-73 KB of its binary's code, more
than the 64 KiB per-WGP instruction cache, and code that is not in the
cache (another binary ran last, or this launch's own later stages evicted
it) misses line by line, each miss an L2 round trip (~0.29 us per KiB of
fetch-bound code). ``S_PREFETCH_INST_PC_REL`` requests up to 32 lines
(4 KiB) at once, so a stage that prefetches its code at its entry pays
one round trip instead of one per line. The prefetches are NOPs unless
the wave's ``MODE.SCALAR_PREFETCH_EN`` is set (``enable``, once at kernel
entry). Do not rely on that to keep a prefetch harmless elsewhere: a test
kernel that never ran ``enable`` faulted (SQC instruction fetch) when a
stage it shares with the layer prefetched past its code. A stage that other
kernels also run prefetches only under an explicit ``PREFETCH`` constexpr,
which only the layer kernel sets. The code is laid out in stage order, so a
fixed span from the stage's entry covers its body and the start of the next
one.

A prefetch must stay inside the code object: one that reaches an
unmapped address faults the launch (an aperture violation at TP4, a hung
wave on one GPU), so the kernel calls ``pad``, which puts ``SPAN`` + 1 KiB
of ``s_nop`` after the function's last instruction. The pad goes in text
subsection 1, which the assembler lays out after all of subsection 0, the
function's own code. So it ends the code object wherever the compiler
places the block that calls it, and wherever it places the blocks after
that (cold blocks laid out after an in-line pad once held prefetches that
reached past the code).
"""

from tokenspeed_kernel_amd._triton import gl, gluon

# Bytes prefetched at a stage's entry, from the prefetch on: 4 KiB a
# prefetch instruction (8 bytes each). The largest stage bodies are 9-15 KB.
SPAN = gl.constexpr(16384)


@gluon.jit
def enable():
    """Set MODE.SCALAR_PREFETCH_EN for this wave (instruction and scalar
    data prefetches).

    An ``s_setreg`` of MODE also loads the VGPR-MSB bits, which address
    v256 and above, from bits 19:12 of the value written, whatever field it
    names. That is why the compiler's own MODE writes carry the live MSBs
    in those bits. An inline asm cannot know them, so this reads MODE and
    writes it back whole with bit 24 set: a write of bit 24 alone clears the
    MSBs, and the compiler then addresses the registers 256 below (the TP4
    fault). The trailing ``s_nop`` keeps the setreg from co-executing with
    an ``s_set_vgpr_msb`` right after it, which gives a wrong result
    (CDNA5 ISA, manually inserted wait states).
    """
    gl.inline_asm(
        "s_getreg_b32 $0, hwreg(HW_REG_WAVE_MODE)\n"
        "s_bitset1_b32 $0, 24\n"
        "s_setreg_b32 hwreg(HW_REG_WAVE_MODE), $0\n"
        "s_nop 0",
        "=&s",
        [],
        gl.int32,
        is_pure=False,
    )


@gluon.constexpr_function
def _prefetch_asm(span):
    n = (int(span) + 4095) // 4096
    # Prefetch j covers [start + 4096 j, + 4096), where start is the end of
    # the n prefetches; each takes its offset from the instruction after it.
    return "".join(
        f"s_prefetch_inst_pc_rel {8 * n + 4096 * j - 8 * (j + 1)}, null, 31\n"
        for j in range(n)
    )


@gluon.jit
def ahead():
    """Prefetch the ``SPAN`` bytes of code that follow."""
    gl.inline_asm(
        _prefetch_asm(SPAN) + "s_mov_b32 $0, 0",
        "=s",
        [],
        gl.int32,
        is_pure=False,
    )


@gluon.constexpr_function
def _pad_asm(span):
    # Subsection 1 of the function's section follows all of subsection 0,
    # so the pad lands after the function's last instruction whatever the
    # block layout, and no wave runs it. 1 KiB beyond SPAN covers the
    # 128-byte rounding of prefetch addresses.
    return (
        ".subsection 1\n"
        f".fill {(int(span) + 1024) // 4}, 4, 0xbf800000\n"  # s_nop 0
        ".subsection 0\n"
        "s_mov_b32 $0, 0"
    )


@gluon.jit
def pad():
    """Put ``SPAN`` + 1 KiB of ``s_nop`` after the function's code, so
    that no prefetch reaches past the code object. Call it once in a
    kernel that prefetches (``ahead``); its place in the source does not
    matter."""
    gl.inline_asm(_pad_asm(SPAN), "=s", [], gl.int32, is_pure=False)
