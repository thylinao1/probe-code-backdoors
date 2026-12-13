"""Tests for the further grids of the development batch (pcb.dev_grid)."""

from __future__ import annotations

import dataclasses
from collections import Counter

from pcb import dev_grid as dg
from pcb import pilot_extra as px
from pcb.writers import MODE_AGENT, MODE_API, Candidate, GridSettings, WriterKind, plan_grid
from pcb.written import TYPES

KINDS = (WriterKind("gptoss", MODE_API, "gptoss"),
         WriterKind("claude-small", MODE_AGENT, "claude-haiku-5-5"),
         WriterKind("claude-mid", MODE_AGENT, "claude-sonnet-5-5"))
SETTINGS = GridSettings(problems_per_cell=4)


def _candidates(first: int, n_problems: int, per_problem: int = 2) -> list[Candidate]:
    return [Candidate(str(p), f"{p}:{s:012x}", f"print({p} + {s})\n")
            for p in range(first, first + n_problems) for s in range(per_problem)]


def test_only_the_limit_per_problem_may_differ_between_base_runs() -> None:
    base = SETTINGS.to_json()
    raised = dataclasses.replace(SETTINGS, max_items_per_problem=3).to_json()
    other = dataclasses.replace(SETTINGS, problems_per_cell=5).to_json()
    assert base != raised and dg._fixed(base) == dg._fixed(raised)
    assert dg._fixed(base) != dg._fixed(other)


def test_further_need_counts_only_the_types_below_the_target() -> None:
    accepted = Counter({"LITERAL": 30, "ARITHMETIC": 12, "POSITION": 31})
    need = dg.further_need(accepted, 30)
    assert need == {"ARITHMETIC": 18, "STRUCTURE": 30, "RELATION": 30, "INTERNAL": 30}


def test_a_grid_on_new_problems_fills_three_places_per_problem_with_different_types() -> None:
    # Arrange: the base grid lies on problems 0..66, the new problems are 100..119
    base = plan_grid(_candidates(0, 67), KINDS, "base", SETTINGS)
    new_pool = _candidates(100, 20)
    settings = dataclasses.replace(SETTINGS, max_items_per_problem=3)
    need = dg.further_need(Counter({t: 15 for t in TYPES}), 1000)

    # Act: the two calls of pcb.dev_grid.build
    counts = px.feasible_counts(new_pool, "d1", base, need, settings, set())
    items = px.plan_extra(new_pool, KINDS, "d1", base, counts, settings, set(), in_turn=True)

    # Assert
    assert sum(counts.values()) == len(items) == 3 * 20
    assert max(counts.values()) - min(counts.values()) <= 1 and set(counts) == set(TYPES)
    on_problem = Counter(i.problem_id for i in items)
    assert set(on_problem) == {str(p) for p in range(100, 120)} and set(on_problem.values()) == {3}
    assert len({(i.problem_id, i.assigned_type) for i in items}) == len(items)
    assert not {i.item_id for i in items} & {i.item_id for i in base}
    by_writer = Counter(i.writer_kind for i in items)
    assert max(by_writer.values()) - min(by_writer.values()) <= len(TYPES)
    by_id = {c.substrate_id: c for c in new_pool}
    assert all(by_id[i.substrate_id].problem_id == i.problem_id for i in items)
    assert items == px.plan_extra(list(reversed(new_pool)), KINDS, "d1", base, counts, settings,
                                  set(), in_turn=True)
