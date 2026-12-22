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

"""Static work plan of a persistent decode monokernel.

A monokernel launch keeps ``grid`` CTAs resident (one per CU) and runs a
fixed list of stages. Stage ``X`` has ``tasks`` independent tasks. Task ``t``
runs on CTA ``(base + t) % grid``. Every CTA walks the stages in plan order
and runs its tasks of each stage, if it has any. A stage with more tasks than
CTAs runs in rounds: task ``t + grid`` runs on the CTA of task ``t``, after it.
Stages hand values to each other only through mailbox regions in a scratch
buffer (``mailbox.py``).

Deadlock freedom rests on one rule, which :class:`Plan` checks: a stage reads
only regions that an earlier stage writes. A CTA then never waits on a task
that it, or a CTA still behind it, has not reached yet. The rule needs every
CTA to be resident at once, so a launch must not exceed one CTA per CU.

A kernel takes its plan as the compile-time string :attr:`Plan.key` (the
plan's canonical JSON), not as the object. Triton's compile hooks serialize
every compile-time argument to JSON, and the full text keeps the compile
cache key exact. The key carries the plan object for the kernel's
compile-time helpers (:class:`PlanKey`).

Placement (``base``) is the main tuning knob. Put a stage on CTAs whose
earlier tasks end early. Put a weight-streaming stage on CTAs that are idle
while other stages produce its inputs. Its weight loads then overlap the wait.
"""

from __future__ import annotations

import functools
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any

# A region starts on its own 256-byte line, so producers of different regions
# never write the same cache line.
REGION_ALIGN_PAIRS = 32

# Production poll bound: check every ~0.5 ms and trap after about 59 s. The
# timeout is POLL_TIMEOUT_MANTISSA << shift ticks of the 100 MHz clock: the
# mantissa is fixed, so the bound is one compile-time shift.
POLL_TIMEOUT_MANTISSA = 11
DEFAULT_POLL_CHECK = 4096
DEFAULT_POLL_TIMEOUT_SHIFT = 29


# MI455X (gfx1250) splits its L2 in two halves, one per Fabric/Cache Die; a
# CU reaches only its own die's half, and a hop between CTAs of different
# dies costs ~0.72 us against ~0.35 within one. The die of a CTA follows its
# program id mod 8.
FCD_OFF = -1
FCD_SPLIT = 2
FCD_GROUPS = ((0, 5, 6, 7), (1, 2, 3, 4))


def fcd_cta(grid: int, group: int, index: int) -> int:
    """The program id of CTA ``index`` (0 .. grid / 2 - 1) of die group
    ``group``."""
    return 8 * (index // 4) + FCD_GROUPS[group][index % 4]


def _aligned(pairs: int) -> int:
    return -(-pairs // REGION_ALIGN_PAIRS) * REGION_ALIGN_PAIRS


@dataclass(frozen=True)
class Stage:
    """One stage of a plan.

    Args:
        name: Stage name, unique in the plan.
        tasks: Independent tasks the stage runs per launch (in rounds when
            more than the grid).
        base: CTA that runs task 0.
        reads: Mailbox regions the stage polls.
        writes: Mailbox regions the stage fills.
        fcd: Die-group placement (:data:`FCD_GROUPS`), or ``FCD_OFF`` for
            the plain ``(base + t) % grid``. A group (0 or 1) puts every
            task on that group's CTAs: task ``t`` runs on the group's CTA
            of index ``(base + t) % (grid // 2)`` (:func:`fcd_cta`).
            ``FCD_SPLIT`` spreads the stage over both groups by one digit of
            the task index: ``t = (o * 2 + g) * fcd_inner + i`` runs on group
            ``g``'s CTA of index ``(base + o * fcd_inner + i) % (grid // 2)``,
            so each group gets the tasks of its ``g``.
        fcd_inner: The digit's stride for ``FCD_SPLIT``.
    """

    name: str
    tasks: int
    base: int
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    fcd: int = -1
    fcd_inner: int = 0


@dataclass(frozen=True)
class Plan:
    """Stages, their placement and the mailbox regions of one monokernel launch.

    Args:
        grid: Resident CTAs of the launch.
        stages: Stages in execution order.
        regions: ``(name, pairs)`` of every mailbox region, per row.
        rows: Token rows the launch serves. Row ``r`` of a region sits
            ``r * row_pairs`` pairs after row 0.
        chain: Consecutive rows that are one request's consecutive tokens
            (1 for decode, ``k + 1`` for a speculative verify of ``k`` draft
            tokens). Row ``r`` is token ``r % chain`` of request
            ``r // chain``. A request's state carries from token to token.
        external: Regions the host fills before the launch (for example in a
            test that runs a suffix of a layer's stages).
        world: Ranks that run the plan together (a tensor-parallel group).
            Every rank runs the same plan, so the deadlock rule holds across
            ranks too: the earliest unfinished stage on any rank reads only
            regions that earlier stages on every rank have written.
        peers: Regions that other ranks write (``Mailbox.put_peer``). A peer
            region holds two copies that alternate by launch: a rank can
            start its next launch while another rank still reads this one,
            but it cannot get two launches ahead, because finishing the next
            launch needs every rank's part of it.
        flags: The peer regions whose pairs are flags
            (``Mailbox.raise_flag_peers``: exactly ``(tag << 32) | 1``).
            ``raise_flag_peers`` and ``Mailbox.poll_flags`` on a peer region
            require it, so a host that stands in for absent ranks (the layer
            bench) knows which pairs to write with that payload.
        poll_check: Retries between realtime clock checks in tagged polls.
            Omission selects the production interval (4096 retries).
        poll_timeout_shift: Poll timeout in 100 MHz ticks is
            ``POLL_TIMEOUT_MANTISSA << shift``.
            Omission selects the production bound (29, about 59 seconds).
            Both bounds are compile-time choices included in the plan key.
        dims: The model's dimensions that the stages read at compile time
            (``schedule.dims``), a frozen dataclass that is part of the plan
            key; None for a model whose stages hold them as constants.
        sentinels: ``(name, words)`` of every sentinel region, per row: plain
            32-bit words whose value is their own readiness (0 is empty, see
            ``Mailbox.store_sentinel_peer``). They sit at the start of the
            scratch in a layout that depends only on ``sentinels`` and
            ``sentinel_rows``, so every plan of a model that declares the
            same ones places them at the same offsets: no other plan's
            region aliases them, and the words stay empty between launches.
            Each holds two copies that alternate by launch, as a peer region.
            Empty for a plan without them.
        sentinel_rows: The rows each sentinel region holds (the model's
            largest launch); at least ``rows`` when ``sentinels`` is set.
    """

    grid: int
    stages: tuple[Stage, ...]
    regions: tuple[tuple[str, int], ...]
    rows: int
    chain: int
    external: tuple[str, ...] = ()
    world: int = 1
    peers: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    poll_check: int = DEFAULT_POLL_CHECK
    poll_timeout_shift: int = DEFAULT_POLL_TIMEOUT_SHIFT
    dims: Any = None
    sentinels: tuple[tuple[str, int], ...] = ()
    sentinel_rows: int = 0
    # __post_init__ derives these fields: the pairs of one row of every
    # region, and the pair offset of each region in row 0.
    row_pairs: int = field(init=False)
    _offsets: dict = field(init=False, compare=False, hash=False, repr=False)
    # Pairs before row 0 of the regions (the sentinel area), and the word
    # offset of each sentinel region's copy 0, row 0.
    sentinel_pairs: int = field(init=False)
    _sentinel_words: dict = field(init=False, compare=False, hash=False, repr=False)

    def __post_init__(self) -> None:
        # The sentinel area first: two copies of sentinel_rows rows of each
        # sentinel region, whatever the plan's rows.
        sentinel_words, words = {}, 0
        for name, row_words in self.sentinels:
            if name in sentinel_words:
                raise ValueError(f"duplicate sentinel region {name!r}")
            sentinel_words[name] = words
            words += 2 * self.sentinel_rows * 2 * _aligned(-(-row_words // 2))
        sentinel_pairs = words // 2
        offsets, offset = {}, 0
        for name, pairs in self.regions:
            if name in offsets or name in sentinel_words:
                raise ValueError(f"duplicate mailbox region {name!r}")
            offsets[name] = sentinel_pairs + offset
            copies = 2 if name in self.peers else 1
            offset += copies * _aligned(pairs)
        object.__setattr__(self, "_offsets", offsets)
        object.__setattr__(self, "row_pairs", offset)
        object.__setattr__(self, "_sentinel_words", sentinel_words)
        object.__setattr__(self, "sentinel_pairs", sentinel_pairs)
        self._check()

    def _check(self) -> None:
        if not 1 <= self.poll_check <= 0xFFFFFFFF:
            raise ValueError("poll_check must fit a positive uint32")
        if not 0 <= self.poll_timeout_shift <= 56:
            raise ValueError("poll_timeout_shift must be between 0 and 56 (int64 ns)")
        if self.rows < 1:
            raise ValueError("a plan serves one row at least")
        if self.sentinels and not self.rows <= self.sentinel_rows:
            raise ValueError("sentinel_rows must cover the plan's rows")
        if self.sentinels and self.world == 1:
            raise ValueError("sentinel regions need a plan of more than one rank")
        if self.chain < 1 or self.rows % self.chain:
            raise ValueError(
                f"{self.rows} rows are not requests of {self.chain} tokens"
            )
        if self.world < 1:
            raise ValueError("a plan runs on one rank at least")
        unknown = [r for r in self.peers if r not in self._offsets]
        if unknown:
            raise ValueError(f"unknown peer regions {unknown}")
        if self.peers and self.world == 1:
            raise ValueError("peer regions need a plan of more than one rank")
        not_peers = [r for r in self.flags if r not in self.peers]
        if not_peers:
            raise ValueError(f"flag regions {not_peers} are not peer regions")
        written = set(self.external)
        names = set()
        for stage in self.stages:
            if stage.name in names:
                raise ValueError(f"duplicate stage {stage.name!r}")
            names.add(stage.name)
            if stage.tasks < 1 or not 0 <= stage.base < self.grid:
                raise ValueError(
                    f"stage {stage.name!r}: {stage.tasks} tasks at base "
                    f"{stage.base} do not fit a grid of {self.grid}"
                )
            if stage.fcd != FCD_OFF:
                self._check_fcd(stage)
            for region in stage.reads + stage.writes:
                if region not in self._offsets and region not in self._sentinel_words:
                    raise ValueError(f"stage {stage.name!r}: unknown region {region!r}")
            # The deadlock-freedom rule: inputs come from earlier stages.
            late = [r for r in stage.reads if r not in written]
            if late:
                raise ValueError(
                    f"stage {stage.name!r} reads {late} before any earlier stage "
                    "writes them"
                )
            written.update(stage.writes)

    def _check_fcd(self, stage: Stage) -> None:
        half = self.grid // 2
        if self.grid % 8:
            raise ValueError("die-group placement needs a grid of 8 CTAs a row")
        if not 0 <= stage.base < half:
            raise ValueError(f"stage {stage.name!r}: group base {stage.base}")
        if stage.fcd in (0, 1):
            if stage.tasks > half:
                raise ValueError(f"stage {stage.name!r}: {stage.tasks} tasks > a group")
        elif stage.fcd == FCD_SPLIT:
            inner = stage.fcd_inner
            if inner < 1 or stage.tasks % (2 * inner) or stage.tasks // 2 > half:
                raise ValueError(
                    f"stage {stage.name!r}: {stage.tasks} tasks do not split by {inner}"
                )
        else:
            raise ValueError(f"stage {stage.name!r}: fcd {stage.fcd}")

    def stage_cta(self, name: str, task: int) -> int:
        """The CTA (program id) that runs task ``task`` of stage ``name``."""
        st = self.stage(name)
        if st.fcd == FCD_OFF:
            return (st.base + task) % self.grid
        half = self.grid // 2
        if st.fcd == FCD_SPLIT:
            inner = st.fcd_inner
            o, rest = divmod(task, 2 * inner)
            g, i = divmod(rest, inner)
            return fcd_cta(self.grid, g, (st.base + o * inner + i) % half)
        return fcd_cta(self.grid, st.fcd, (st.base + task) % half)

    def stage_ctas(self, name: str) -> list[int]:
        """The CTA of each task of stage ``name`` (first round)."""
        st = self.stage(name)
        return [self.stage_cta(name, t) for t in range(min(st.tasks, self.grid))]

    def only(self, names: tuple[str, ...]) -> Plan:
        """This plan with only the stages ``names`` (for example, to test a
        module's stages alone). The regions that those stages read before one
        of them writes become ``external``, for the host to fill."""
        stages = tuple(stage for stage in self.stages if stage.name in names)
        missing = set(names) - {stage.name for stage in stages}
        if missing:
            raise KeyError(f"no stages {sorted(missing)}")
        written, external = set(self.external), list(self.external)
        for stage in stages:
            external += [r for r in stage.reads if r not in written]
            written.update(stage.reads + stage.writes)
        return Plan(
            grid=self.grid,
            stages=stages,
            regions=self.regions,
            rows=self.rows,
            chain=self.chain,
            external=tuple(dict.fromkeys(external)),
            world=self.world,
            peers=self.peers,
            flags=self.flags,
            poll_check=self.poll_check,
            poll_timeout_shift=self.poll_timeout_shift,
            dims=self.dims,
        )

    def with_rows(self, rows: int) -> Plan:
        """This plan for ``rows`` rows of one token each (``chain`` 1), with
        the same stages and regions: the plan of a part of a launch that
        serves only some of its rows. A mailbox of it at the part's first
        row addresses those rows' regions."""
        return _with_rows(self, rows)

    def stage(self, name: str) -> Stage:
        """The stage named ``name``. Raises ``KeyError`` when the plan has no
        such stage."""
        for stage in self.stages:
            if stage.name == name:
                return stage
        raise KeyError(name)

    def has_stage(self, name: str) -> bool:
        """Whether the plan has a stage named ``name``."""
        return any(stage.name == name for stage in self.stages)

    def offset(self, region: str) -> int:
        """Pair offset of row 0 of ``region`` in the scratch buffer (copy 0
        of a peer region)."""
        return self._offsets[region]

    def is_peer(self, region: str) -> bool:
        """Whether other ranks write ``region``."""
        return region in self.peers

    def is_flag(self, region: str) -> bool:
        """Whether peer region ``region`` holds flags (``flags``)."""
        return region in self.flags

    def peer_copy(self, region: str) -> int:
        """Pairs between the two copies of peer region ``region``."""
        if region not in self.peers:
            raise ValueError(f"{region} is not a peer region")
        return _aligned(dict(self.regions)[region])

    def is_sentinel(self, region: str) -> bool:
        """Whether ``region`` is a sentinel region (``sentinels``)."""
        return region in self._sentinel_words

    def sentinel_word(self, region: str) -> int:
        """Word offset of copy 0, row 0 of sentinel region ``region``."""
        return self._sentinel_words[region]

    def sentinel_row_words(self, region: str) -> int:
        """Words between two rows of sentinel region ``region``."""
        return 2 * _aligned(-(-dict(self.sentinels)[region] // 2))

    def sentinel_copy_words(self, region: str) -> int:
        """Words between the two copies of sentinel region ``region``."""
        return self.sentinel_rows * self.sentinel_row_words(region)

    @property
    def scratch_pairs(self) -> int:
        """Pairs of the scratch buffer this plan needs."""
        return self.sentinel_pairs + self.rows * self.row_pairs

    @property
    def key(self) -> PlanKey:
        """Canonical JSON of the plan, the form a kernel takes it in."""
        fields = {
            "grid": self.grid,
            "stages": [_stage_key(stage) for stage in self.stages],
            "regions": self.regions,
            "rows": self.rows,
            "chain": self.chain,
            "external": self.external,
            "world": self.world,
            "peers": self.peers,
            "flags": self.flags,
            "poll_check": self.poll_check,
            "poll_timeout_shift": self.poll_timeout_shift,
        }
        if self.sentinels:
            fields["sentinels"] = self.sentinels
            fields["sentinel_rows"] = self.sentinel_rows
        if self.dims is not None:
            fields["dims"] = asdict(self.dims)
        return PlanKey(json.dumps(fields, separators=(",", ":")), self)


def _stage_key(stage: Stage) -> dict:
    # Die-group fields appear only when set, so a plan without them keeps
    # the key (and the compile cache) it had before they existed.
    fields = asdict(stage)
    if stage.fcd == FCD_OFF:
        del fields["fcd"], fields["fcd_inner"]
    return fields


@functools.cache
def _with_rows(plan: Plan, rows: int) -> Plan:
    return replace(plan, rows=rows, chain=1)


class PlanKey(str):
    """A plan's canonical JSON text that also carries the plan.

    As a ``str`` it serializes, hashes and compares by its text, so it is a
    valid compile-time kernel argument. The kernel's compile-time helpers read
    the plan from :attr:`plan`.
    """

    plan: Plan

    def __new__(cls, text: str, plan: Plan) -> PlanKey:
        key = super().__new__(cls, text)
        key.plan = plan
        return key


def placement(bases: dict[str, int], names: tuple[str, ...]) -> tuple[int, ...]:
    """The base CTA of each stage ``names`` from ``bases``, a stage module's
    placement table, which must name exactly those stages in that order."""
    if tuple(bases) != names:
        raise ValueError(f"bases must place {names}, got {tuple(bases)}")
    return tuple(bases.values())


# Layers sharing one step counter tell their launches apart by layer slot.
LAYER_SLOTS = 64


def launch_tag(step: int, layer: int) -> int:
    """Host copy of the device tag of ``layer``'s launch at ``step``."""
    return (step * LAYER_SLOTS + layer + 1) & 0xFFFFFFFF


__all__ = ["LAYER_SLOTS", "Plan", "PlanKey", "Stage", "launch_tag", "placement"]
