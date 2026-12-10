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


"""Prepared TP4/TP8 all-gather and broadcast of a few KB of 32-bit words.

The sampling path gathers each rank's top-k candidates and broadcasts the
sampled tokens: payloads of a few KB that a general collective spends tens
of microseconds on. Here every rank stores its words, each tagged with the
call's epoch in one 64-bit slot, into every rank's mailbox, then polls its
own mailbox until every source's tags match. A tag and its word land in one
store, so a slot needs no separate flag and no clearing.

Two mailboxes alternate by epoch. A rank starts call ``n`` only after it
received every rank's words of call ``n - 1``, so every rank has finished
reading the mailbox of call ``n - 2`` that call ``n`` overwrites. A broadcast
exchanges with every rank too, to keep that guarantee.
"""

import torch
from tokenspeed_kernel._triton import gl, gluon, triton
from tokenspeed_kernel.ops.communication._iris import IrisGroup, allocation_bytes
from tokenspeed_kernel.ops.communication._iris.all_reduce import _iris_group_heap_base

_NUM_WARPS = 4
_WORDS_PER_LANE = 2


class IrisWordExchange:
    """All-gather and broadcast of up to ``max_words`` 32-bit words per rank
    over a TP4/TP8 group, through tagged mailboxes on the Iris heap.

    Every rank makes the same calls in one stream order. Each workgroup keeps
    its own epoch on the device (graph replays advance it), so calls of any
    size may interleave.
    """

    @staticmethod
    def heap_bytes(world_size: int, max_words: int) -> int:
        """Iris heap bytes for a group of ``world_size`` and ``max_words``."""
        programs = IrisWordExchange._max_programs(max_words)
        return allocation_bytes(
            (2, world_size, max_words), torch.int64
        ) + allocation_bytes((programs,), torch.int32)

    @staticmethod
    def _block(warp_size: int) -> int:
        return _WORDS_PER_LANE * warp_size * _NUM_WARPS

    @staticmethod
    def _max_programs(max_words: int) -> int:
        # The smallest block (wave32) bounds the workgroup count.
        return triton.cdiv(max_words, IrisWordExchange._block(32))

    def __init__(self, peers: IrisGroup, max_words: int) -> None:
        if peers.world_size not in (4, 8):
            raise ValueError(
                f"the Iris word exchange serves 4 or 8 ranks, got {peers.world_size}"
            )
        if max_words <= 0:
            raise ValueError(f"max_words must be positive, got {max_words}")
        self.peers = peers
        self.max_words = max_words
        self._warp_size = triton.runtime.driver.active.get_current_target().warp_size
        self._block = self._block(self._warp_size)
        # Tags start at epoch 1: zeroed slots are empty.
        self.mailbox = peers.ctx.zeros(
            (2, peers.world_size, max_words), dtype=torch.int64
        )
        self.epochs = peers.ctx.zeros(
            (self._max_programs(max_words),), dtype=torch.int32
        )

    def serves(self, nbytes: int) -> bool:
        """Whether a call of ``nbytes`` per rank fits: whole words, at most
        ``max_words``. Every rank of a call shares this answer."""
        return 0 < nbytes and nbytes % 4 == 0 and nbytes // 4 <= self.max_words

    def all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None:
        """Every rank's ``input`` bytes into ``output``, in rank order
        (``all_gather_single``). Both must be contiguous; ``output`` holds
        ``world_size`` times ``input``'s bytes."""
        if not (input.is_contiguous() and output.is_contiguous()):
            raise ValueError("the Iris word exchange takes contiguous tensors")
        if output.nbytes != self.peers.world_size * input.nbytes:
            raise ValueError(
                f"output holds {output.nbytes} bytes, not {self.peers.world_size} "
                f"times the input's {input.nbytes}"
            )
        self._launch(
            input.view(-1).view(torch.int32), output.view(-1).view(torch.int32), False
        )

    def broadcast(self, tensor: torch.Tensor) -> None:
        """Group rank 0's ``tensor`` bytes into every rank's, in place.
        ``tensor`` must be contiguous."""
        if not tensor.is_contiguous():
            raise ValueError("the Iris word exchange takes contiguous tensors")
        words = tensor.view(-1).view(torch.int32)
        self._launch(words, words, True)

    def _launch(
        self, input: torch.Tensor, output: torch.Tensor, broadcast: bool
    ) -> None:
        words = input.numel()
        if not 0 < words <= self.max_words:
            raise ValueError(f"{words} words do not fit {self.max_words}")
        programs = triton.cdiv(words, self._block)
        mailbox_offset = self.mailbox.data_ptr() - self.peers.addresses[self.peers.rank]
        iris_lamport_word_exchange[(programs,)](
            input,
            output,
            self.mailbox,
            self.epochs,
            self.peers.addresses[: self.peers.world_size],
            mailbox_offset,
            words,
            self.max_words,
            RANK=self.peers.rank,
            BROADCAST=broadcast,
            BLOCK=self._block,
            WARP_SIZE=self._warp_size,
            num_warps=_NUM_WARPS,
        )


# Retries before a poll traps: tens of seconds of waiting.
_SPIN_LIMIT = gl.constexpr(1 << 24)


@gluon.jit
def _poll(at, valid, tag, first):
    """The tagged slots at ``at`` (``tag`` where not ``valid``; those lanes
    read ``first``, a valid slot), loaded at system scope.

    Another GPU's stores bypass this GPU's L2, and an atomic load executes
    in the L2, so it can keep returning a stale line. A system-scope load
    (``SCOPE_SYS``) reads past the L2."""
    got = gl.inline_asm_elementwise(
        "global_load_b64 $0, $1, off scope:SCOPE_SYS\ns_wait_loadcnt 0x0",
        "=&v,v",
        [gl.where(valid, at, first)],
        dtype=gl.int64,
        is_pure=False,
        pack=1,
    )
    return gl.where(valid, got, tag)


@gluon.jit
def _pause_or_trap(flag):
    """Sleep before a poll's retry, or trap the wave if any lane's ``flag``
    is nonzero. On gfx1250 polls that retry without sleeping starve the
    peers' stores, and the exchange livelocks. ``s_trap`` is a scalar
    instruction: it runs whatever EXEC holds, so the asm branches on the
    flag itself rather than sit under a masked-off branch."""
    gl.inline_asm_elementwise(
        "s_mov_b32 vcc_hi, 0\n"
        "v_cmp_ne_u32 vcc_lo, 0, $1\n"
        "s_cmp_eq_u64 vcc, 0\n"
        "s_cbranch_scc1 1f\n"
        "s_trap 2\n"
        "1:\n"
        "s_sleep 1\n"
        "v_mov_b32 $0, 0",
        "=v,v,~{vcc}",
        [flag],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit(do_not_specialize=["mailbox_offset", "words", "max_words"])
def iris_lamport_word_exchange(
    input,
    output,
    mailbox,
    epochs,
    heaps,
    mailbox_offset,
    words,
    max_words,
    RANK: gl.constexpr,
    BROADCAST: gl.constexpr,
    BLOCK: gl.constexpr,
    WARP_SIZE: gl.constexpr,
):
    """Exchange ``words`` int32 words of every rank (see the module docs).

    Args:
        input: This rank's ``words`` int32 words.
        output: ``[world, words]`` int32, rank-major; with BROADCAST,
            ``[words]`` that receives group rank 0's words (it may be
            ``input``).
        mailbox: Local ``[2, world, max_words]`` int64 tagged slots: the
            epoch in the upper half, the word in the lower.
        epochs: ``[programs]`` int32, each workgroup's last epoch.
        heaps: The group's heap base addresses.
        mailbox_offset: The mailbox's offset in a heap.
        words: Words per rank.
        max_words: The mailbox's words per source.
        RANK: This rank in the group.
        BROADCAST: Keep only group rank 0's words, in ``output``.
        BLOCK: Words a workgroup moves per pass.
        WARP_SIZE: Lanes per wave.
    """
    WORLD: gl.constexpr = len(heaps)
    NUM_WARPS: gl.constexpr = gl.num_warps()
    gl.static_assert(BLOCK % (WARP_SIZE * NUM_WARPS) == 0)
    layout: gl.constexpr = gl.BlockedLayout(
        [BLOCK // (WARP_SIZE * NUM_WARPS)], [WARP_SIZE], [NUM_WARPS], [0]
    )
    program = gl.program_id(0)
    epoch = gl.load(epochs + program) + 1
    tag = epoch.to(gl.uint32).to(gl.int64) << 32
    # Mailbox offsets grow with max_words: int64.
    parity = (epoch & 1).to(gl.int64) * WORLD * max_words
    offsets = gl.arange(0, BLOCK, layout=layout)
    for start in range(program * BLOCK, words, gl.num_programs(0) * BLOCK):
        index = start + offsets
        valid = index < words
        word = gl.load(input + index, mask=valid, other=0)
        slot = tag | word.to(gl.uint32).to(gl.int64)
        mine = parity + RANK * max_words + index
        # System scope on both sides: another GPU's store does not update
        # this GPU's L2, so a plain or ".cv" poll can spin on a stale line.
        # A 64-bit atomic store and a 64-bit load are single-copy atomic: a slot never mixes a new
        # tag with an old word.
        for step in gl.static_range(WORLD):
            peer = (RANK + step) % WORLD
            base = (_iris_group_heap_base(peer, heaps) + mailbox_offset).to(
                gl.pointer_type(gl.int64)
            )
            gl.atomic_store(base + mine, slot, mask=valid, sem="relaxed", scope="sys")
        for source in gl.static_range(WORLD):
            at = mailbox + parity + source * max_words + index
            got = _poll(at, valid, tag, mailbox)
            spins = 0
            while gl.max(((got >> 32).to(gl.int32) != epoch).to(gl.int32), 0) != 0:
                spins += 1
                # Fail-stop: a peer that never arrives traps the launch
                # rather than hold the GPU.
                _pause_or_trap(gl.full([BLOCK], spins > _SPIN_LIMIT, gl.int32, layout))
                got = _poll(at, valid, tag, mailbox)
            value = got.to(gl.int32)
            if BROADCAST:
                if source == 0:
                    gl.store(output + index, value, mask=valid)
            else:
                gl.store(output + source * words + index, value, mask=valid)
    gl.store(epochs + program, epoch)
