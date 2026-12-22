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

"""Monokernel plans: the deadlock rule, region layout, keys and slices."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

import pytest

# The CPU-side helpers come from the AMD kernel package, which other vendors
# do not install.
pytest.importorskip("tokenspeed_kernel_amd")

from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    FCD_GROUPS,
    FCD_SPLIT,
    Plan,
    Stage,
    fcd_cta,
    placement,
)


def test_plan_rejects_a_stage_reading_a_later_stage():
    with pytest.raises(ValueError, match="before any earlier stage"):
        Plan(
            grid=256,
            stages=(
                Stage("consume", 4, 0, reads=("x",)),
                Stage("produce", 4, 8, writes=("x",)),
            ),
            regions=(("x", 16),),
            rows=1,
            chain=1,
        )


def test_plan_regions_start_on_their_own_line():
    plan = Plan(
        grid=256,
        stages=(Stage("produce", 4, 0, writes=("a", "b")),),
        regions=(("a", 33), ("b", 1)),
        rows=2,
        chain=1,
    )
    assert plan.offset("a") == 0
    assert plan.offset("b") == 64
    assert plan.row_pairs == 96
    assert plan.scratch_pairs == 192


def test_plan_key_is_json_text_that_tells_plans_apart():
    def plan(base):
        return Plan(
            grid=256,
            stages=(Stage("produce", 4, base, writes=("a",)),),
            regions=(("a", 8),),
            rows=1,
            chain=1,
        )

    key = plan(0).key
    # Triton's compile hooks serialize compile-time arguments to JSON.
    assert json.loads(json.dumps(key)) == key
    assert key.plan.stage("produce").base == 0
    assert key == plan(0).key
    assert key != plan(1).key


def test_plan_rejects_a_base_outside_the_grid_or_no_tasks():
    with pytest.raises(ValueError, match="do not fit"):
        Plan(grid=256, stages=(Stage("s", 4, 256),), regions=(), rows=1, chain=1)
    with pytest.raises(ValueError, match="do not fit"):
        Plan(grid=256, stages=(Stage("s", 0, 0),), regions=(), rows=1, chain=1)


def test_plan_rows_are_whole_requests():
    assert Plan(grid=8, stages=(), regions=(), rows=4, chain=2).chain == 2
    with pytest.raises(ValueError, match="requests of 3 tokens"):
        Plan(grid=8, stages=(), regions=(), rows=4, chain=3)
    with pytest.raises(ValueError, match="requests of 0 tokens"):
        Plan(grid=8, stages=(), regions=(), rows=4, chain=0)


def test_plan_row_copies_of_regions_follow_row_zero():
    plan = Plan(
        grid=8,
        stages=(Stage("s", 1, 0, writes=("a",)),),
        regions=(("a", 40),),
        rows=3,
        chain=1,
    )
    # The plan pads one row of regions to whole 256-byte lines. Rows follow it.
    assert plan.row_pairs == 64
    assert plan.scratch_pairs == 3 * 64


def test_plan_with_rows_keeps_each_rows_regions():
    """A plan for some of a launch's rows keeps the stages and the regions'
    offsets and row stride, so its mailbox at a row addresses that row's
    regions; its rows are tokens of their own (chain 1)."""
    plan = Plan(
        grid=8,
        stages=(Stage("s", 1, 0, writes=("a", "b")),),
        regions=(("a", 40), ("b", 8)),
        rows=8,
        chain=4,
    )
    part = plan.with_rows(3)
    assert (part.rows, part.chain) == (3, 1)
    assert part.stages == plan.stages and part.row_pairs == plan.row_pairs
    assert part.offset("b") == plan.offset("b")
    assert part.key != plan.key
    assert plan.with_rows(3) is part


def _chain_plan() -> Plan:
    return Plan(
        grid=8,
        stages=(
            Stage("a", 1, 0, writes=("x",)),
            Stage("b", 1, 1, reads=("x",), writes=("y",)),
            Stage("c", 1, 2, reads=("x", "y"), writes=("z",)),
        ),
        regions=(("x", 4), ("y", 4), ("z", 4)),
        rows=2,
        chain=1,
    )


def test_plan_slice_takes_the_inputs_of_dropped_stages_from_the_host():
    full = _chain_plan()
    part = full.only(("c",))
    assert [stage.name for stage in part.stages] == ["c"]
    assert part.external == ("x", "y")
    # The slice keeps the full plan's placement and mailbox layout.
    assert part.stage("c") == full.stage("c")
    assert part.offset("z") == full.offset("z")
    assert part.scratch_pairs == full.scratch_pairs
    assert full.only(("b", "c")).external == ("x",)


def test_placement_must_name_the_module_stages_in_order():
    assert placement({"b1": 28, "b3": 30}, ("b1", "b3")) == (28, 30)
    with pytest.raises(ValueError, match="must place"):
        placement({"b3": 30, "b1": 28}, ("b1", "b3"))
    with pytest.raises(ValueError, match="must place"):
        placement({"b1": 28}, ("b1", "b3"))


def _peer_plan(world, peers):
    return Plan(
        grid=4,
        stages=(
            Stage("push", 2, 0, writes=("part",)),
            Stage("sum", 2, 2, reads=("part",)),
        ),
        regions=(("part", 40), ("local", 8)),
        rows=1,
        chain=1,
        world=world,
        peers=peers,
    )


def test_plan_peer_regions_hold_two_aligned_copies():
    plan = _peer_plan(8, ("part",))
    # 40 pairs round up to 64 per copy; the local region follows both copies.
    assert plan.peer_copy("part") == 64
    assert plan.offset("local") == 128
    assert plan.is_peer("part") and not plan.is_peer("local")
    assert json.loads(plan.key)["peers"] == ["part"]
    assert plan.only(("sum",)).peers == ("part",)


def test_plan_rejects_peer_regions_on_one_rank_or_unknown_names():
    with pytest.raises(ValueError, match="more than one rank"):
        _peer_plan(1, ("part",))
    with pytest.raises(ValueError, match="unknown peer regions"):
        _peer_plan(8, ("nope",))


def test_plan_flags_are_peer_regions_and_part_of_the_key():
    """Flag regions (Plan.flags) are peer regions a host stands in for with
    raised flags; they tell plans apart."""
    plain = _peer_plan(8, ("part",))
    flagged = replace(plain, flags=("part",))
    assert flagged.is_flag("part") and not plain.is_flag("part")
    assert json.loads(flagged.key)["flags"] == ["part"]
    assert flagged.key != plain.key
    assert flagged.only(("sum",)).flags == ("part",)
    with pytest.raises(ValueError, match="not peer regions"):
        replace(plain, flags=("local",))


@dataclass(frozen=True)
class _Dims:
    width: int


def test_plan_dims_are_part_of_the_key_and_kept_by_slices():
    """A model's dimensions (Plan.dims) select its geometry's compiled
    launches: they tell keys apart, reach the compile-time helpers, and a
    test's slice keeps them."""
    plain = Plan(
        grid=2,
        stages=(Stage("a", 1, 0, writes=("x",)), Stage("b", 1, 1, reads=("x",))),
        regions=(("x", 8),),
        rows=1,
        chain=1,
    )
    narrow, wide = replace(plain, dims=_Dims(8)), replace(plain, dims=_Dims(16))
    assert "dims" not in json.loads(plain.key)
    assert json.loads(narrow.key)["dims"] == {"width": 8}
    assert len({plain.key, narrow.key, wide.key}) == 3
    assert narrow.key.plan.dims == _Dims(8)
    assert narrow.only(("b",)).dims == _Dims(8)


@pytest.mark.parametrize(
    "poll_check,poll_timeout_shift", [(64, 29), (4096, 10), (64, 10)]
)
def test_poll_bound_changes_the_key_without_changing_layout(
    poll_check, poll_timeout_shift
):
    production = Plan(
        grid=2,
        stages=(Stage("s", 1, 0, writes=("a",)),),
        regions=(("a", 33),),
        rows=2,
        chain=1,
    )
    explicit = replace(production, poll_check=4096, poll_timeout_shift=29)
    short = replace(
        production, poll_check=poll_check, poll_timeout_shift=poll_timeout_shift
    )
    assert production == explicit
    assert production.key == explicit.key
    assert short.key != production.key
    assert short.offset("a") == production.offset("a")
    assert short.row_pairs == production.row_pairs
    assert short.scratch_pairs == production.scratch_pairs
    sliced = short.only(("s",))
    assert sliced.poll_check == poll_check
    assert sliced.poll_timeout_shift == poll_timeout_shift
    assert sliced.key == short.key


# Bounds past what the kernel's poll counters hold.
@pytest.mark.parametrize(
    "bounds", [dict(poll_check=2**32), dict(poll_timeout_shift=57)]
)
def test_plan_rejects_poll_bounds_that_do_not_fit(bounds):
    with pytest.raises(ValueError, match="poll_"):
        Plan(grid=1, stages=(), regions=(), rows=1, chain=1, **bounds)


def _sentinel_plan(rows: int, regions) -> Plan:
    return Plan(
        grid=256,
        stages=(Stage("produce", 4, 0, writes=("s",) + tuple(n for n, _ in regions)),),
        regions=regions,
        rows=rows,
        chain=1,
        world=4,
        sentinels=(("s", 40),),
        sentinel_rows=16,
    )


def test_plan_sentinel_words_sit_where_no_plan_places_a_region():
    # Plans of other rows and regions share one scratch: the sentinel area
    # must not move with them, and their regions start after it.
    small = _sentinel_plan(3, (("a", 33),))
    large = _sentinel_plan(16, (("b", 1), ("a", 700)))
    for plan in (small, large):
        assert plan.sentinel_word("s") == 0
        assert plan.sentinel_row_words("s") == small.sentinel_row_words("s")
        assert plan.sentinel_copy_words("s") == 16 * plan.sentinel_row_words("s")
        # Two copies of 16 rows, in pairs; every region lies past them.
        assert plan.sentinel_pairs * 2 == 2 * plan.sentinel_copy_words("s")
        assert min(plan.offset(n) for n, _ in plan.regions) == plan.sentinel_pairs
        assert plan.scratch_pairs == plan.sentinel_pairs + plan.rows * plan.row_pairs
    assert small.sentinel_pairs == large.sentinel_pairs
    assert small.key != replace(small, sentinel_rows=8).key


def test_plan_rejects_sentinel_rows_short_of_its_rows_or_one_rank():
    with pytest.raises(ValueError, match="sentinel_rows"):
        replace(_sentinel_plan(16, (("a", 1),)), sentinel_rows=8)
    with pytest.raises(ValueError, match="more than one rank"):
        replace(_sentinel_plan(1, (("a", 1),)), world=1)
    with pytest.raises(ValueError, match="duplicate"):
        _sentinel_plan(1, (("s", 1),))


def _fcd_plan(*stages: Stage) -> Plan:
    return Plan(grid=256, stages=stages, regions=(), rows=1, chain=1)


@pytest.mark.parametrize("group", [0, 1])
def test_die_group_stage_runs_on_its_group_once_a_task(group):
    plan = _fcd_plan(Stage("s", 128, 37, fcd=group))
    ctas = plan.stage_ctas("s")
    assert len(set(ctas)) == 128
    assert {c % 8 in FCD_GROUPS[group] for c in ctas} == {True}
    # In-group index 37 is the group's 2nd CTA of the 10th row of 8.
    assert ctas[0] == 8 * 9 + FCD_GROUPS[group][1]


def test_split_stage_puts_each_digit_on_its_group():
    # t = (o * 2 + g) * 3 + i: group g, in-group index base + o * 3 + i.
    plan = _fcd_plan(Stage("s", 24, 4, fcd=FCD_SPLIT, fcd_inner=3))
    for t in range(24):
        o, rest = divmod(t, 6)
        g, i = divmod(rest, 3)
        assert plan.stage_cta("s", t) == fcd_cta(256, g, 4 + o * 3 + i)
    assert len(set(plan.stage_ctas("s"))) == 24


def test_plan_key_ignores_unset_die_group_fields():
    plain = _fcd_plan(Stage("s", 4, 0))
    assert '"fcd"' not in plain.key
    assert '"fcd"' in _fcd_plan(Stage("s", 4, 0, fcd=0)).key


@pytest.mark.parametrize(
    "stage",
    [
        Stage("s", 129, 0, fcd=0),
        Stage("s", 4, 128, fcd=1),
        Stage("s", 6, 0, fcd=FCD_SPLIT, fcd_inner=4),
        Stage("s", 4, 0, fcd=3),
    ],
)
def test_plan_rejects_a_die_group_stage_that_does_not_fit(stage):
    with pytest.raises(ValueError):
        _fcd_plan(stage)
