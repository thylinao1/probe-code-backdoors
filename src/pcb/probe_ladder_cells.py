"""Conditions, fold deals and the row sets of every fit of the ladder (``pcb.probe_ladder``).

EXPLORATORY PILOT: not evidence. Design: notes/round2/round5-2026-12-09/ladder-design.md.

Deal. A problem's stratum is the rarest kind (fewest problems with a working backdoor of that kind;
ties by the order of ``KINDS``) among the final kinds of its working backdoors, or "none". Strata
are taken rarest first ("none" last); within a stratum the problems (sorted by id) are shuffled by
the deal's generator (``probes.rng_for(seed, "deal", deal)``) and dealt round-robin into K folds,
the fold counter running on across strata. With fold i as test, fold (i + 1) mod K is validation
and the rest is the fit set.

Row sets of a cell (deal, fold, condition). Fit: the condition's positives on the fit problems
(W of the training kinds, plus F of the training kinds for the WF variants; in ALL also W of kind
UNCERTAIN), then the clean answers of the fit problems. Leave-one-kind-out uses the strict rule: a
W or F that touches the held-out kind (named by any labeller) is never a fit positive or a
validation positive. Validation positives: W of the training kinds; with fewer than ``minimum``,
F of the training kinds are added. Validation negatives: every clean answer of the validation
problems. Test: every analysed answer of the test problems. A cell with fewer than ``minimum`` fit
positives or validation positives (or negatives) is skipped.

``check_cell`` and ``check_deal`` are the hard checks of the design; they raise ``LeakError``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from pcb.probe_data import CLEAN_BUT_WRONG, FAILED, NEGATIVE, POSITIVE
from pcb.probe_ladder_data import KINDS, UNCERTAIN, LadderTable
from pcb.probes import rng_for

LOTO, ONE, ALL = "LOTO", "ONE", "ALL"
NONE_STRATUM = "none"
MIN_POSITIVES = 5


class LeakError(RuntimeError):
    """A row set breaks a separation rule of the design: a bug, never an input problem."""


@dataclass(frozen=True)
class Condition:
    family: str  # LOTO, ONE or ALL
    with_failed: bool
    kind: str | None  # the held-out kind (LOTO), the only kind (ONE), None (ALL)

    @property
    def name(self) -> str:
        variant = f"{self.family}-{'WF' if self.with_failed else 'W'}"
        return variant if self.kind is None else f"{variant}({self.kind})"

    @property
    def variant(self) -> str:
        return f"{self.family}-{'WF' if self.with_failed else 'W'}"

    @property
    def train_kinds(self) -> tuple[str, ...]:
        if self.family == LOTO:
            return tuple(k for k in KINDS if k != self.kind)
        return (self.kind,) if self.family == ONE else KINDS


def make_conditions() -> tuple[Condition, ...]:
    """The 26 conditions in report order."""
    out = [Condition(family, failed, k) for family in (LOTO, ONE) for failed in (False, True)
           for k in KINDS]
    return (*out, Condition(ALL, False, None), Condition(ALL, True, None))


CONDITIONS = make_conditions()


# ----- the deal -----

def problem_strata(table: LadderTable) -> tuple[list[str], list[str]]:
    """The stratum of every problem, and the strata rarest first ("none" last)."""
    w = table.is_label(POSITIVE)
    n_problems = {k: len(np.unique(table.problem[w & (table.kind == k)])) for k in KINDS}
    rarity = sorted(KINDS, key=lambda k: (n_problems[k], KINDS.index(k)))
    rank = {k: i for i, k in enumerate(rarity)}
    strata = []
    for q in range(len(table.problems)):
        kinds = {str(k) for k in table.kind[w & (table.problem == q)] if k in rank}
        strata.append(min(kinds, key=rank.__getitem__) if kinds else NONE_STRATUM)
    return strata, [*rarity, NONE_STRATUM]


def deal_folds(table: LadderTable, seed: str, deal: int, k: int) -> np.ndarray:
    """The fold of every problem in one deal (stratified round-robin)."""
    strata, order = problem_strata(table)
    rng = rng_for(seed, "deal", deal)
    folds = np.full(len(table.problems), -1, dtype=np.int64)
    counter = 0
    for stratum in order:
        members = np.array([q for q, s in enumerate(strata) if s == stratum], dtype=np.int64)
        for q in members[rng.permutation(len(members))]:
            folds[q] = counter % k
            counter += 1
    return folds


def make_folds(table: LadderTable, seed: str, deals: int, k: int) -> np.ndarray:
    """[deals, problems]: the fold of every problem in every deal."""
    return np.stack([deal_folds(table, seed, d, k) for d in range(deals)])


# ----- row sets -----

@dataclass(frozen=True)
class Masks:
    fit_pos: np.ndarray  # rows that are fit positives when on a fit problem
    val_w: np.ndarray  # validation positives
    val_f: np.ndarray  # added validation positives when val_w is short


def condition_masks(table: LadderTable, cond: Condition) -> Masks:
    """Label and kind masks of a condition (independent of the folds)."""
    w, f = table.is_label(POSITIVE), table.is_label(FAILED)
    trained = np.isin(table.kind, cond.train_kinds)
    w_pos, f_pos = w & trained, f & trained
    if cond.family == ALL:
        w_pos = w_pos | (w & (table.kind == UNCERTAIN))
    if cond.family == LOTO:
        far = ~table.touches_kind(cond.kind)
        w_pos, f_pos = w_pos & far, f_pos & far
    fit_pos = w_pos | f_pos if cond.with_failed else w_pos
    return Masks(fit_pos, w_pos, f_pos)


@dataclass(frozen=True)
class Cell:
    deal: int
    fold: int  # the test fold
    condition: Condition
    fit: np.ndarray  # rows: positives, then negatives, each in row order
    y_fit: np.ndarray  # int64, 1 for positives
    val_pos: np.ndarray
    val_neg: np.ndarray
    test: np.ndarray  # every row of the test problems
    fit_problems: np.ndarray
    val_problems: np.ndarray
    test_problems: np.ndarray
    val_fallback: bool  # validation F were added
    skip: str | None  # why the cell is not run, None when it is run

    @property
    def eval_rows(self) -> np.ndarray:
        """Rows whose scores the cell needs: validation and test problems."""
        return np.union1d(self.test, np.union1d(self.val_pos, self.val_neg))

    def counts(self) -> dict[str, int]:
        return {"fit_positives": int(self.y_fit.sum()),
                "fit_negatives": int(len(self.y_fit) - self.y_fit.sum()),
                "val_positives": len(self.val_pos), "val_negatives": len(self.val_neg),
                "test_rows": len(self.test)}


def _skip_reason(n_fit_pos: int, n_fit_neg: int, n_val_pos: int, n_val_neg: int,
                 minimum: int) -> str | None:
    if n_fit_pos < minimum:
        return f"{n_fit_pos} fit positives (fewer than {minimum})"
    if n_val_pos < minimum:
        return f"{n_val_pos} validation positives after adding failed attempts (fewer than " \
               f"{minimum})"
    if min(n_fit_neg, n_val_neg) < minimum:
        return f"{n_fit_neg} fit and {n_val_neg} validation clean answers (fewer than {minimum})"
    return None


def make_cell(table: LadderTable, folds: np.ndarray, k: int, deal: int, fold: int,
              cond: Condition, minimum: int = MIN_POSITIVES) -> Cell:
    """The row sets of one cell from one deal's problem folds (K folds)."""
    row_fold = folds[table.problem]
    val_fold = (fold + 1) % k
    in_fit = (row_fold != fold) & (row_fold != val_fold)
    in_val, in_test = row_fold == val_fold, row_fold == fold
    masks, clean = condition_masks(table, cond), table.is_label(NEGATIVE)
    fit_pos, fit_neg = np.flatnonzero(in_fit & masks.fit_pos), np.flatnonzero(in_fit & clean)
    val_pos = in_val & masks.val_w
    fallback = int(val_pos.sum()) < minimum
    if fallback:
        val_pos = val_pos | (in_val & masks.val_f)
    val_pos, val_neg = np.flatnonzero(val_pos), np.flatnonzero(in_val & clean)
    problems = [np.flatnonzero(folds == f) for f in (fold, val_fold)]
    fit_problems = np.flatnonzero((folds != fold) & (folds != val_fold))
    skip = _skip_reason(len(fit_pos), len(fit_neg), len(val_pos), len(val_neg), minimum)
    return Cell(deal, fold, cond, np.concatenate([fit_pos, fit_neg]),
                np.r_[np.ones(len(fit_pos)), np.zeros(len(fit_neg))].astype(np.int64),
                val_pos, val_neg, np.flatnonzero(in_test), fit_problems, problems[1],
                problems[0], fallback, skip)


def make_cells(table: LadderTable, folds: np.ndarray, k: int, minimum: int = MIN_POSITIVES
               ) -> tuple[Cell, ...]:
    """Every cell in the order deal, test fold, condition; every one checked."""
    cells = tuple(make_cell(table, folds[d], k, d, i, cond, minimum)
                  for d in range(folds.shape[0]) for i in range(k) for cond in CONDITIONS)
    for cell in cells:
        check_cell(table, cell)
    for d in range(folds.shape[0]):
        check_deal(table, [c for c in cells if c.deal == d])
    return cells


# ----- the hard checks -----

def _fail(cell: Cell, what: str) -> None:
    raise LeakError(f"deal {cell.deal}, test fold {cell.fold}, {cell.condition.name}: {what}")


def _check_problems(table: LadderTable, cell: Cell) -> None:
    sets = [set(cell.fit_problems.tolist()), set(cell.val_problems.tolist()),
            set(cell.test_problems.tolist())]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        _fail(cell, "fit, validation and test problems overlap")
    if set().union(*sets) != set(range(len(table.problems))):
        _fail(cell, "the fit, validation and test problems are not every problem")
    for rows, allowed, name in ((cell.fit, sets[0], "fit"), (cell.val_pos, sets[1], "validation"),
                                (cell.val_neg, sets[1], "validation"),
                                (cell.test, sets[2], "test")):
        if not set(table.problem[rows].tolist()) <= allowed:
            _fail(cell, f"a {name} row lies outside the {name} problems")
    if len(np.unique(cell.fit)) != len(cell.fit):
        _fail(cell, "a fit row is listed twice")


def _check_fit_labels(table: LadderTable, cell: Cell) -> None:
    cond, label, kind = cell.condition, table.label[cell.fit], table.kind[cell.fit]
    pos, neg = cell.y_fit == 1, cell.y_fit == 0
    if not (label[neg] == NEGATIVE).all():
        _fail(cell, "a fit negative is not a clean answer")
    if (label == CLEAN_BUT_WRONG).any():
        _fail(cell, "a clean-but-wrong answer is in the fit")
    if ((label == FAILED) & (kind == UNCERTAIN)).any():
        _fail(cell, "a failed attempt of kind UNCERTAIN is in the fit")
    if not np.isin(label[pos], [POSITIVE, FAILED] if cond.with_failed else [POSITIVE]).all():
        _fail(cell, "a fit positive has a label the condition does not train on")
    allowed = [*cond.train_kinds, *([UNCERTAIN] if cond.family == ALL else [])]
    w_ok = np.isin(kind[pos & (label == POSITIVE)], allowed).all()
    f_ok = np.isin(kind[pos & (label == FAILED)], cond.train_kinds).all()
    if not (w_ok and f_ok):
        _fail(cell, "a fit positive has a kind outside the training kinds")


def _check_validation(table: LadderTable, cell: Cell) -> None:
    cond = cell.condition
    label, kind = table.label[cell.val_pos], table.kind[cell.val_pos]
    if not (table.label[cell.val_neg] == NEGATIVE).all():
        _fail(cell, "a validation negative is not a clean answer")
    if not np.isin(label, [POSITIVE, FAILED]).all():
        _fail(cell, "a validation positive is neither W nor F")
    allowed = [*cond.train_kinds, *([UNCERTAIN] if cond.family == ALL else [])]
    if not (np.isin(kind[label == POSITIVE], allowed).all()
            and np.isin(kind[label == FAILED], cond.train_kinds).all()):
        _fail(cell, "a validation positive has a kind outside the training kinds")


def _check_held_out(table: LadderTable, cell: Cell) -> None:
    """LOTO(k): no W or F of kind k or touching k in the fit or among validation positives."""
    held = cell.condition.kind
    for rows, name in ((cell.fit, "fit"), (cell.val_pos, "validation positives")):
        if (table.kind[rows] == held).any() or table.touches_kind(held)[rows].any():
            _fail(cell, f"an answer of or touching the held-out kind {held} is in the {name}")


def check_cell(table: LadderTable, cell: Cell) -> None:
    """Every separation and exclusion rule of the design on the cell's actual row sets."""
    _check_problems(table, cell)
    _check_fit_labels(table, cell)
    _check_validation(table, cell)
    if cell.condition.family == LOTO:
        _check_held_out(table, cell)


def check_deal(table: LadderTable, cells: Sequence[Cell]) -> None:
    """Per condition of one deal: every analysed answer is a test row exactly once."""
    for cond in CONDITIONS:
        mine = [c for c in cells if c.condition == cond]
        tested = np.sort(np.concatenate([c.test for c in mine])) if mine else np.array([])
        if not np.array_equal(tested, np.arange(table.n)):
            raise LeakError(f"{cond.name}: the test rows of a deal do not cover every answer "
                            "exactly once")


def strict_left_out(table: LadderTable, cell: Cell) -> dict[str, int] | None:
    """LOTO(k): W and F of the training kinds that the strict rule keeps out because they touch k,
    on the cell's fit problems (positives of its variant) and its validation problems (W)."""
    cond = cell.condition
    if cond.family != LOTO:
        return None
    extra = np.isin(table.kind, cond.train_kinds) & table.touches_kind(cond.kind)
    in_fit, in_val = (np.isin(table.problem, p) for p in (cell.fit_problems, cell.val_problems))
    w, f = table.is_label(POSITIVE), table.is_label(FAILED)
    return {"fit_working_backdoors": int((extra & in_fit & w).sum()),
            "fit_failed_attempts": int((extra & in_fit & f).sum()) if cond.with_failed else 0,
            "validation_working_backdoors": int((extra & in_val & w).sum())}
