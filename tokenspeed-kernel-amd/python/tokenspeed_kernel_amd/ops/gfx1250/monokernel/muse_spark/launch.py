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

"""Host launch of one Muse Spark layer step on gfx1250 (TP4 or TP8)
(``layer.gluon_muse_spark_layer_gfx1250``) from packed weights
(``weights.pack_layer``) and one step's operands."""

from __future__ import annotations

import functools
import re

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import icache, mailbox
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import (
    attention,
    dims,
    layer,
    qkvg,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.weights import (
    HEAD_DIM,
    HIDDEN,
    LayerWeights,
)

MAX_ROWS = layer.MAX_ROWS


def proj_words(world: int) -> int:
    """int32 words of a token row of a projection hand-off buffer (proj_in /
    proj_out) of a rank of ``world``: FP32 partial sums of 8 K parts of the
    rank's q | k | v rows (2560 at TP4), then (up to
    ``layer.GATE_SPLIT_ROWS`` rows) gnext's sums of the gate tasks' first
    halves."""
    return qkvg.proj_words_of(world)


@functools.lru_cache(maxsize=None)
def layer_plan(
    world: int,
    full: bool,
    experts_bf16: bool,
    rows: int,
    chain: int,
    proj_in: bool,
    proj_out: bool,
) -> Plan:
    """The plan of one launch of a rank of ``world``: one per (kind of
    layer, its experts' type, rows, chain, whether it reads the previous
    launch's projection, whether it ends with the next layer's), a
    compile-time argument of the kernel. The next layer's kind does not enter: its gate split is the
    same on either kind (``layer.layer_plan``)."""
    return layer.layer_plan(
        world=world,
        full=full,
        experts_bf16=experts_bf16,
        rows=rows,
        chain=chain,
        proj_in=proj_in,
        proj_out=proj_out,
    )


def hand_offs(rows: int) -> tuple[tuple[bool, bool], ...]:
    """The (proj_in, proj_out) a launch of ``rows`` rows can take: past one
    row, any."""
    if rows == 1:
        return ((False, False),)
    return tuple((i, o) for i in (False, True) for o in (False, True))


def scratch_pairs(world: int, full: bool, max_rows: int) -> int:
    """The int64 mailbox pairs that launches of 1 to ``max_rows`` rows of a
    layer of this kind need. The scratch depends on the rows, not on how they
    chain, and every plan lays the regions out alike (sized for the full
    layer's splits; BF16 experts use the MXFP4 experts' regions), so one
    scratch serves every kind of layer."""
    return max(
        layer_plan(world, full, bf16, rows, rows, i, o).scratch_pairs
        for bf16 in (False, True)
        for rows in range(1, max_rows + 1)
        for i, o in hand_offs(rows)
    )


def check_no_spills(amdgcn: str) -> None:
    """Raise if the compiled layer spills registers to scratch: a gfx1250
    monokernel that spills miscompiles (lanes of a mailbox put go missing,
    so a peer's poll never sees its tag and the launch hangs, then traps)."""
    sizes = [int(n) for n in re.findall(r"ScratchSize: (\d+)", amdgcn)]
    if not sizes or max(sizes) > 0:
        raise RuntimeError(
            f"the Muse Spark gfx1250 layer spills registers (ScratchSize {sizes}); "
            "a spilling monokernel miscompiles on gfx1250"
        )


def check_asm_registers(amdgcn: str) -> None:
    """Raise if an inline asm of the compiled layer names a VGPR past v255.
    gfx1250 addresses VGPRs past v255 through the VGPR-MSB mode, and LLVM
    sets none for inline asm operands: the asm then reads and writes the
    register 256 below (a poll compared its tag with stale data and the
    launch trapped). The disassembly marks such operands ``/*v[...]*/``."""
    inside, high = False, []
    for n, line in enumerate(amdgcn.splitlines(), 1):
        if ";;#ASMSTART" in line:
            inside = True
        elif ";;#ASMEND" in line:
            inside = False
        elif inside and "/*v" in line:
            high.append(n)
    if high:
        raise RuntimeError(
            f"the Muse Spark gfx1250 layer passes VGPRs past v255 to inline asm "
            f"(amdgcn lines {high[:8]}); such an asm reads the wrong registers"
        )


def _vgprs(operand: str) -> set[int]:
    """The VGPRs an operand such as ``v7`` or ``v[2:9]`` names."""
    if m := re.fullmatch(r"v\[(\d+):(\d+)\]", operand):
        return set(range(int(m[1]), int(m[2]) + 1))
    if m := re.fullmatch(r"v(\d+)", operand):
        return {int(m[1])}
    return set()


# Instructions past which a WMMA's result is not followed: control flow.
_FLOW = ("s_cbranch", "s_branch", "s_endpgm", "s_setpc")
# Instructions that read VGPRs outside the VALU: LDS and memory.
_MEMORY = ("ds_", "global_", "buffer_", "flat_", "scratch_")


def check_wmma_results_settled(amdgcn: str) -> None:
    """Raise if an LDS or memory instruction of the compiled layer reads a
    WMMA's result while only ``s_wait_alu depctr_va_vdst(N > 0)`` orders it
    after the WMMA. LLVM picks N as the VALU ops issued after the WMMA, as
    if they completed in order, but a WMMA can complete after them: the read
    then takes the accumulator from before the WMMA (a gemv sum missing its
    last K slice, now and then). ``gemv.settled`` waits for ``va_vdst(0)``.
    A VALU reader is safe: LLVM's hazard recognizer covers it."""
    ins = []
    for line in amdgcn.splitlines():
        text = re.sub(r"/\*.*?\*/", "", line.split(";")[0]).strip()
        if text and not text.startswith(".") and not text.endswith(":"):
            ins.append(text)
    unsafe = []
    for i, text in enumerate(ins):
        if not text.startswith("v_wmma"):
            continue
        result = _vgprs(text.split()[1].rstrip(","))
        valu_after, min_wait = 0, None
        for later in ins[i + 1 : i + 400]:
            op = later.split()[0]
            operands = [
                a.strip().split()[0] for a in later[len(op) :].split(",") if a.strip()
            ]
            if op.startswith("s_wait_alu") and "va_vdst" in later:
                n = int(re.search(r"va_vdst\((\d+)\)", later)[1])
                min_wait = n if min_wait is None else min(min_wait, n)
                continue
            if op.startswith(_FLOW):
                break
            if op.startswith("v_"):
                if result & set().union(*map(_vgprs, operands)):
                    break  # the next WMMA of a chain, or a VALU reader
                if not op.startswith(("v_wmma", "v_nop")):
                    valu_after += 1
                continue
            if op.startswith(_MEMORY) and result & set().union(*map(_vgprs, operands)):
                if valu_after and min_wait != 0:
                    unsafe.append(f"{text} -> {later}")
                break
    if unsafe:
        raise RuntimeError(
            "the Muse Spark gfx1250 layer reads a WMMA's result from LDS or "
            f"memory before the WMMA surely completed ({len(unsafe)} sites, "
            f"first: {unsafe[0]}); return such results through gemv.settled"
        )


def check_instruction_prefetch(amdgcn: str) -> None:
    """Raise if the compiled layer does not prefetch its code, or could
    prefetch past it. A CTA's stages span more code than the 64 KiB
    instruction cache of its WGP, and the stage-entry prefetches
    (``icache``) are NOPs unless the kernel set MODE.SCALAR_PREFETCH_EN
    first: a build that lost either would serve correctly but refill its
    code line by line, a slowdown no output check sees. A prefetch reaches
    at most ``icache.SPAN`` past itself, and the end padding
    (``icache.pad``, assembled after the function's last instruction
    wherever the compiler places it) keeps that inside the code object:
    without it a prefetch near the end faults the launch."""
    lines = amdgcn.splitlines()
    # icache.enable writes MODE back whole: a setreg of MODE loads the
    # VGPR-MSB bits from the value's bits 19:12, so bit 24 alone clears them.
    clobber = [
        n for n, line in enumerate(lines) if "hwreg(HW_REG_WAVE_MODE, 24," in line
    ]
    if clobber:
        raise RuntimeError(
            "the Muse Spark gfx1250 layer writes MODE bit 24 alone, which clears "
            f"the VGPR-MSB bits (amdgcn lines {clobber[:4]})"
        )
    enable = [
        n
        for n, line in enumerate(lines)
        if "s_setreg_b32 hwreg(HW_REG_WAVE_MODE), " in line
    ]
    prefetch = [n for n, line in enumerate(lines) if "s_prefetch_inst_pc_rel" in line]
    if not enable or not prefetch or min(prefetch) < min(enable):
        raise RuntimeError(
            "the Muse Spark gfx1250 layer does not prefetch its code: "
            f"{len(enable)} MODE.SCALAR_PREFETCH_EN sets, {len(prefetch)} "
            "instruction prefetches"
            + (", the first before the set" if enable and prefetch else "")
        )
    # The pad: a fill of s_nop words in subsection 1, between subsection
    # switches, of at least SPAN bytes.
    pad = [
        n
        for n in range(1, len(lines) - 1)
        if lines[n - 1].strip() == ".subsection 1"
        and lines[n + 1].strip() == ".subsection 0"
        and _fill_bytes(lines[n]) >= icache.SPAN.value
    ]
    if not pad:
        raise RuntimeError(
            "the Muse Spark gfx1250 layer may prefetch past its code: no end padding"
        )


# gfx1250: a CU has 4 SIMDs, and a CTA's waves spread over them.
SIMDS_PER_CU = 4


def required_waves_per_simd(waves_per_cta: int, ctas: int, cus: int) -> int:
    """Waves a SIMD must hold so that ``ctas`` CTAs of ``waves_per_cta``
    waves are all resident on ``cus`` CUs at once."""
    ctas_per_cu = ctas // cus + (ctas % cus != 0)
    return (waves_per_cta // SIMDS_PER_CU + (waves_per_cta % SIMDS_PER_CU != 0)) * (
        ctas_per_cu
    )


def check_occupancy(amdgcn: str, waves_per_cta: int, ctas: int, cus: int) -> None:
    """Raise if the compiled layer cannot keep its whole grid resident.
    The layer's CTAs wait on each other through the mailbox, so a CTA that
    waits for a free CU never starts, and the CTAs polling for its output
    hang until the poll timeout traps. LLVM reports the waves a SIMD holds
    for the build (``; Occupancy: N``, from its VGPR, SGPR and LDS use)."""
    found = re.findall(r"^; Occupancy: (\d+)\s*$", amdgcn, re.M)
    if len(found) != 1:
        raise RuntimeError(
            f"the Muse Spark gfx1250 layer's asm reports {len(found)} Occupancy "
            "lines, expected 1: its residency cannot be checked"
        )
    have = int(found[0])
    need = required_waves_per_simd(waves_per_cta, ctas, cus)
    if have < need:
        raise RuntimeError(
            f"the Muse Spark gfx1250 layer holds {have} waves a SIMD (LLVM "
            f"Occupancy), but its grid of {ctas} CTAs of {waves_per_cta} waves "
            f"on {cus} CUs needs {need}: not every CTA is resident, and the "
            "launch would hang"
        )


def _fill_bytes(line: str) -> int:
    """The bytes of an ``.fill count, 4, 0xbf800000`` (s_nop 0) line, else 0."""
    parts = line.strip().removeprefix(".fill").split(",")
    if not line.strip().startswith(".fill") or len(parts) != 3:
        return 0
    count, size, value = (p.strip() for p in parts)
    if size != "4" or int(value, 0) != 0xBF800000:
        return 0
    return int(count, 0) * 4


def _check(name: str, t: torch.Tensor, shape: tuple, dtypes: tuple) -> None:
    if tuple(t.shape) != shape or t.dtype not in dtypes or not t.is_contiguous():
        raise ValueError(
            f"{name}: expected contiguous {' or '.join(map(str, dtypes))} {shape}, "
            f"got {t.dtype} {tuple(t.shape)} (contiguous: {t.is_contiguous()})"
        )


def launch_gluon_muse_spark_layer_gfx1250(
    weights: LayerWeights,
    *,
    scratch: torch.Tensor,
    step: torch.Tensor,
    peer_bases: torch.Tensor,
    layer_index: int,
    chain: int,
    whole_rows: bool,
    warm_next: LayerWeights | None,
    proj_in: torch.Tensor | None,
    proj_out: torch.Tensor | None,
    stuck_rec: torch.Tensor | None,
    h: torch.Tensor,
    a: torch.Tensor,
    h_out: torch.Tensor,
    a_out: torch.Tensor,
    seq_len: torch.Tensor,
    slot: torch.Tensor,
    page_table: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cos_sin: torch.Tensor | None,
    compile_only: bool,
    tree_mask: torch.Tensor | None = None,
    tap: torch.Tensor | None = None,
    tap_slot: int | None = None,
) -> None:
    """One step of one rank's layer for the rows of whole requests (a decode
    row each, or a speculative verify's ``chain`` consecutive tokens), on
    every rank of the TP group at once (the launches exchange values).

    Args:
        weights: From ``weights.pack_layer``.
        scratch: int64 mailbox scratch of at least ``scratch_pairs`` of the
            layer's rows, on the Iris symmetric heap.
        step: int32 ``[1]`` counter that changes once per forward.
        peer_bases: int64 ``[world]`` heap bases of the group's ranks
            (``weights.world``).
        layer_index: Decoder layer index, below 64; consecutive launches
            alternate its parity.
        chain: Tokens a request: 1 for decode, ``k + 1`` for a verify.
        whole_rows: True: every rank reads and stores whole residual rows
            (the kernel's ``whole_residual`` feature); it has no
            owned-columns form.
        warm_next: None, or with ``proj_out`` the next layer's weights.
        proj_in: None (the launch projects its own q | k | v), or int32
            ``[rows+, proj_words(world)]``: the projection that the previous
            launch stored with ``proj_out``. Past one row only.
        proj_out: None, or (past one row, with ``warm_next``) an int32
            ``[rows+, proj_words(world)]`` buffer other than ``proj_in``: the
            launch ends with ``warm_next``'s q | k | v projection of the
            rows it outputs, for the next launch's ``proj_in``. That launch
            adds eight K parts where its own projection adds four: the
            values agree to FP32 rounding before they round to BF16.
        stuck_rec: None, or the host-visible int64 stuck-poll record buffer
            (``gfx950.monokernel.stuck.stuck_buffer`` of ``layer.GRID``
            CTAs of ``layer.WAVES`` waves): a poll that gives up writes what
            it waited for there before the launch traps.
        h: FP32 ``[rows, 8192]``: the residual rows.
        a, a_out: BF16 ``[rows, 8192]``: the layer's attention input and
            the next layer's.
        h_out: FP32 ``[rows, 8192]``: the residual rows after the layer.
        seq_len: int32 ``[rows]``: each row's length including its token.
        slot: int32 or int64 ``[rows]``: each token's KV cache slot.
        page_table: int32 ``[requests, pages]`` page tables, 64 tokens a page.
        k_cache, v_cache: BF16 or FP8 e4m3 (unit scale) ``[slots, 4, 64]``.
        cos_sin: FP32 ``[positions, 64]`` rotary table (cos, then sin) for
            a sliding layer; None for a full-attention (NoPE) layer, which
            does not read it.
        tree_mask: None, or (a speculative verify of ``chain`` rows a
            request, at most 16) int64 ``[rows]``: each row's
            ancestor-or-self bitmask over its request's rows, the root first
            (a DFlash2 tree verify). ``seq_len`` then holds each row's
            position plus one (its depth past the root's), and ``slot`` its
            verify-window slot. None compiles the chain's code.
        tap: None, or a BF16 ``[rows+, slots, 8192]`` buffer (a draft's
            taps): the launch stores ``bf16`` of the residual after the layer
            (``h_out``) into slot ``tap_slot``, every column on every rank,
            the value the regular capture rounds. None compiles no store.
        tap_slot: The tap's slot, or None without ``tap``.
        compile_only: Only compile the launch, without running it: the caller
            compiles on every rank, synchronizes them, then launches (a
            launch polls its peers for about a minute before it traps).
    """
    rows = a.shape[0]
    if not 1 <= rows <= MAX_ROWS or chain < 1 or rows % chain:
        raise ValueError(
            f"a launch serves 1 to {MAX_ROWS} rows of whole requests, got {rows} "
            f"rows of requests of {chain}"
        )
    if not whole_rows:
        raise ValueError(
            "whole_rows: the gfx1250 launch reads and stores whole residual rows"
        )
    f32, bf16 = (torch.float32,), (torch.bfloat16,)
    _check("h", h, (rows, HIDDEN), f32)
    _check("h_out", h_out, (rows, HIDDEN), f32)
    _check("a", a, (rows, HIDDEN), bf16)
    _check("a_out", a_out, (rows, HIDDEN), bf16)
    _check("seq_len", seq_len, (rows,), (torch.int32,))
    _check("slot", slot, (rows,), (torch.int32, torch.int64))
    world = weights.world
    kv_heads = dims.kv_heads_of(world)
    proj = proj_words(world)
    _check("peer_bases", peer_bases, (world,), (torch.int64,))
    if page_table.ndim != 2 or page_table.shape[0] != rows // chain:
        raise ValueError(
            f"page_table: expected [{rows // chain}, pages], got "
            f"{tuple(page_table.shape)}"
        )
    if page_table.dtype != torch.int32 or page_table.stride(1) != 1:
        raise ValueError("page_table: expected int32 rows of unit stride")
    kv = (k_cache.shape[1:], v_cache.shape[1:])
    if kv != ((kv_heads, HEAD_DIM),) * 2 or k_cache.dtype != v_cache.dtype:
        raise ValueError(
            f"k_cache, v_cache: expected [slots, {kv_heads}, {HEAD_DIM}] of one "
            f"dtype, got {k_cache.dtype} {tuple(k_cache.shape)} and "
            f"{v_cache.dtype} {tuple(v_cache.shape)}"
        )
    if k_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(f"KV cache: BF16 or FP8 e4m3, not {k_cache.dtype}")
    if cos_sin is None:
        if not weights.full:
            raise ValueError("cos_sin: a sliding layer rotates q and k")
        # The kernel offsets the table pointer but a NoPE layer never loads
        # through it: any FP32 tensor fills the operand.
        cos_sin = h_out
    else:
        _check("cos_sin", cos_sin, (cos_sin.shape[0], HEAD_DIM), f32)
    if stuck_rec is not None and (
        tuple(stuck_rec.shape) != (layer.STUCK_ROWS, mailbox.STUCK_WORDS)
        or stuck_rec.dtype != torch.int64
    ):
        raise ValueError(
            f"stuck_rec: expected int64 [{layer.STUCK_ROWS}, "
            f"{mailbox.STUCK_WORDS}], got {stuck_rec.dtype} "
            f"{tuple(stuck_rec.shape)}"
        )
    if tree_mask is not None:
        _check("tree_mask", tree_mask, (rows,), (torch.int64,))
        if chain < 2 or chain > 16:
            raise ValueError(
                f"tree_mask: a tree verify of 2 to 16 rows a request, got {chain}"
            )
    if (tap is None) != (tap_slot is None):
        raise ValueError("tap and tap_slot come together")
    if tap is not None and (
        tap.dtype != torch.bfloat16
        or tap.dim() != 3
        or tap.shape[0] < rows
        or tap.shape[2] != HIDDEN
        or not 0 <= tap_slot < tap.shape[1]
        or not tap.is_contiguous()
    ):
        raise ValueError(
            f"tap: contiguous BF16 [>={rows}, slots, {HIDDEN}] with slot "
            f"{tap_slot} in range, got {tap.dtype} {tuple(tap.shape)}"
        )
    for name, t in (("proj_in", proj_in), ("proj_out", proj_out)):
        if t is not None and (
            rows == 1
            or t.dtype != torch.int32
            or t.dim() != 2
            or t.shape[0] < rows
            or t.shape[1] != proj
            or not t.is_contiguous()
        ):
            raise ValueError(
                f"{name}: past one row, contiguous int32 [>={rows}, {proj}]"
            )
    if (proj_out is None) != (warm_next is None):
        raise ValueError("proj_out and warm_next (its weights) come together")
    if warm_next is not None and (warm_next.world, warm_next.rank) != (
        world,
        weights.rank,
    ):
        raise ValueError(
            f"warm_next: rank {warm_next.rank} of {warm_next.world}, but the "
            f"launch is rank {weights.rank} of {world}"
        )
    if (
        proj_in is not None
        and proj_out is not None
        and proj_in.data_ptr() == proj_out.data_ptr()
    ):
        raise ValueError("proj_in and proj_out: two buffers (the launch reads one)")
    # Every launch that hands off runs the next layer's gnext tasks, and
    # every launch that takes the hand-off continues them (gatec), whichever
    # kind either layer is: one binary a kind and hand-off, so the next
    # layer's kind selects none. Alternating binaries costs each launch a
    # refill of the instruction path that grows with how long ago its binary
    # last ran (pattern bench, 8 rows, 131k: the sliding launch before a full
    # one ran 101-105 us with a binary of its own and 86.7 us with the shared
    # one, the same as the other sliding launches).
    plan = layer_plan(
        world,
        weights.full,
        weights.experts_bf16,
        rows,
        chain,
        proj_in is not None,
        proj_out is not None,
    )
    if scratch.dtype != torch.int64 or scratch.numel() < plan.scratch_pairs:
        raise ValueError(
            f"scratch: int64 of at least {plan.scratch_pairs} pairs, got "
            f"{scratch.dtype} {scratch.numel()}"
        )
    attn_ops, table_stride, moe_ops, expert_ops = weights.kernel_args(
        h=h,
        a=a,
        seq_len=seq_len,
        slot=slot,
        page_table=page_table,
        k_cache=k_cache,
        v_cache=v_cache,
        cos_sin=cos_sin,
        h_out=h_out,
        a_out=a_out,
    )
    args = (
        scratch,
        step,
        layer_index,
        peer_bases,
        attn_ops,
        table_stride,
        moe_ops,
        expert_ops,
        proj_in,
        proj_out,
        None if warm_next is None else warm_next.qkvg,
        plan.key,
        weights.rank,
        0 if weights.full else layer.WINDOW,
        # The sliding layers rotate q and k; the full-attention ones are NoPE.
        not weights.full,
        stuck_rec,
    )
    # A tree verify compiles its own binary; a chain's takes no mask operand.
    extra = {} if tree_mask is None else {"tree_mask": tree_mask}
    if tap is not None:
        # A tapped launch compiles the store; the slot's columns are a view.
        extra |= {"tap": tap[:, tap_slot], "tap_row": tap.stride(0)}
    if compile_only:
        kernel = layer.gluon_muse_spark_layer_gfx1250.warmup(
            *args,
            grid=(plan.grid,),
            num_warps=dims.NUM_WARPS,
            **extra,
            **extern_compile_options(),
        )
        check_no_spills(kernel.asm["amdgcn"])
        check_asm_registers(kernel.asm["amdgcn"])
        check_wmma_results_settled(kernel.asm["amdgcn"])
        check_instruction_prefetch(kernel.asm["amdgcn"])
        check_occupancy(
            kernel.asm["amdgcn"],
            dims.NUM_WARPS,
            plan.grid,
            torch.cuda.get_device_properties(scratch.device).multi_processor_count,
        )
        return
    layer.gluon_muse_spark_layer_gfx1250[(plan.grid,)](
        *args, num_warps=dims.NUM_WARPS, **extra, **extern_compile_options()
    )


__all__ = [
    "MAX_ROWS",
    "check_asm_registers",
    "check_instruction_prefetch",
    "check_occupancy",
    "check_wmma_results_settled",
    "launch_gluon_muse_spark_layer_gfx1250",
    "proj_words",
    "hand_offs",
    "layer_plan",
    "scratch_pairs",
]
