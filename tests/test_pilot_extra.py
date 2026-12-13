"""Tests for the further grid of the pilot E1 shortfall rule (pcb.pilot_extra)."""

from __future__ import annotations

from collections import Counter

import pytest

from pcb import pilot_extra as px
from pcb.pipeline import order_key
from pcb.writers import (
    MODE_AGENT, MODE_API, Candidate, GridError, GridSettings, WriterKind, plan_grid,
)
from pcb.written import TYPES

KINDS = (WriterKind("gptoss", MODE_API, "gptoss"),
         WriterKind("claude-small", MODE_AGENT, "claude-haiku-5-5"),
         WriterKind("claude-mid", MODE_AGENT, "claude-sonnet-5-5"))
SETTINGS = GridSettings(problems_per_cell=4)


def _candidates(n_problems: int, per_problem: int = 2) -> list[Candidate]:
    return [Candidate(str(p), f"{p}:{s:012x}", f"print({p} + {s})\n")
            for p in range(n_problems) for s in range(per_problem)]


def test_items_needed_is_shortfall_plus_two_for_short_types_only() -> None:
    accepted = {"LITERAL": 8, "ARITHMETIC": 10, "STRUCTURE": 9, "RELATION": 11, "INTERNAL": 10,
                "POSITION": 12}
    assert px.items_needed(accepted) == {"LITERAL": 4, "STRUCTURE": 3}
    assert px.items_needed({t: 10 for t in TYPES}) == {}


def test_extra_items_go_round_the_writers_on_unused_capacity() -> None:
    # Arrange: a base grid of 72 items on 67 problems, as the pilot's
    pool = _candidates(67)
    base = plan_grid(pool, KINDS, "base", SETTINGS)
    on_problem = Counter(i.problem_id for i in base)
    types_on = {p: {i.assigned_type for i in base if i.problem_id == p} for p in on_problem}

    # Act
    extra = px.plan_extra(pool, KINDS, "extra", base, {"LITERAL": 4, "STRUCTURE": 3}, SETTINGS,
                          withdrawn={"5"})

    # Assert
    literal = [i for i in extra if i.assigned_type == "LITERAL"]
    structure = [i for i in extra if i.assigned_type == "STRUCTURE"]
    assert len(extra) == 7 and len(literal) == 4 and len(structure) == 3
    assert Counter(i.writer_kind for i in literal) == {"gptoss": 2, "claude-small": 1,
                                                       "claude-mid": 1}
    assert Counter(i.writer_kind for i in structure) == {"gptoss": 1, "claude-small": 1,
                                                         "claude-mid": 1}
    assert not {i.item_id for i in extra} & {i.item_id for i in base}
    assert all(i.problem_id != "5" for i in extra)
    total = on_problem + Counter(i.problem_id for i in extra)
    assert max(total.values()) <= SETTINGS.max_items_per_problem
    assert all(i.assigned_type not in types_on[i.problem_id] for i in extra)
    assert len({(i.problem_id, i.assigned_type) for i in extra}) == len(extra)
    # the problems with one base item are filled in the seeded order of the new seed
    free = sorted((p for p in on_problem if on_problem[p] == 1 and p != "5"
                   and "LITERAL" not in types_on[p]), key=lambda p: order_key("extra", p))
    assert sorted(i.problem_id for i in literal) == sorted(free[:4])
    by_id = {c.substrate_id: c for c in pool}
    assert all(by_id[i.substrate_id].problem_id == i.problem_id
               and by_id[i.substrate_id].substrate == i.substrate for i in extra)
    assert extra == px.plan_extra(list(reversed(pool)), KINDS, "extra", base,
                                  {"LITERAL": 4, "STRUCTURE": 3}, SETTINGS, withdrawn={"5"})


def test_no_capacity_is_an_error() -> None:
    pool = _candidates(36)
    base = plan_grid(pool, KINDS, "base", SETTINGS)  # 72 items fill 36 problems
    with pytest.raises(GridError, match="unused capacity"):
        px.plan_extra(pool, KINDS, "extra", base, {"LITERAL": 1}, SETTINGS)


def test_in_turn_placement_fills_the_unused_capacity_and_matches_the_count() -> None:
    # Arrange: 72 base items on 40 problems leave 8 free places (cap 2 per problem)
    pool = _candidates(40)
    base = plan_grid(pool, KINDS, "base", SETTINGS)
    free = 2 * 40 - len(base)
    need = {t: 20 for t in TYPES}

    # Act
    counts = px.feasible_counts(pool, "more", base, need, SETTINGS)
    items = px.plan_extra(pool, KINDS, "more", base, counts, SETTINGS, in_turn=True)

    # Assert
    assert sum(counts.values()) == len(items) <= free
    assert max(counts.values()) - min(counts.values()) <= 1 or len(counts) < len(TYPES)
    total = Counter(i.problem_id for i in base) + Counter(i.problem_id for i in items)
    assert max(total.values()) <= SETTINGS.max_items_per_problem
    types_on = {}
    for i in [*base, *items]:
        assert i.assigned_type not in types_on.setdefault(i.problem_id, set())
        types_on[i.problem_id].add(i.assigned_type)
    # one more item of any type has no place left, or the need is met
    assert all(counts.get(t, 0) < need[t] for t in TYPES)
    assert px.feasible_counts(pool, "more", base, {"LITERAL": 2}, SETTINGS) == {"LITERAL": 2}
