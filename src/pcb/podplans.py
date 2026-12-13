"""The plans and command lines of the sampled draws on a Runpod pod (used by ``pcb.podrun``).

Two settings, each fixed by a DECISIONS row:

- ``long`` (part 2 rows 43 and 45): thinking cap 32,768, window 49,152, draws 1 to 3, batches of
  64 items, the rerun in batches of 32; plans ``cheap`` and ``full``; run folders
  ``r2-mon-q35-9b-sampled-*``.
- ``short`` (part 2 row 46): thinking cap 4,096, window 16,384 (the engine settings of the greedy
  run ``r2-mon-q35-9b-thinking``), draws 1 to 5, batches of 256 items, the rerun in batches of 64;
  plans ``cheap4k`` and ``full4k``; run folders ``r2-mon-q35-9b-sampled4k-*``.

Both use the same model, revision, prompt, decoding (``qwen-precise``), seed rule and item lists.
Each command is the cluster job ``cluster/monitor_local.sbatch`` of the cap check's longer arm
(labels27b-full-e3, Qwen/Qwen3.5-9B, thinking, probe_test) with the setting's cap, window and
batch size and the sampled options ``--decoding qwen-precise --draw D``, its paths mapped from
``~/pcb`` to ``/workspace``. A cheap plan runs its draws on the 16 cheap items; a full plan runs
its draws on the 629 items, then 32 items of draw 1 again. A plan can be limited to some draws,
so the draws can be split across pods; the rerun goes with draw 1.

Standard library only (and pcb.cloudrun); no print.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pcb import cloudrun as cr

POD_ROOT = "/workspace"
MODEL = "Qwen/Qwen3.5-9B"
PINNED_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
REVISION_FILE = cr.runner_revision_file(MODEL)
LABEL_RUN = "labels27b-full-e3"
POOL_FILE = "runs/twins/pool/pool.jsonl"
MODE, SPLITS, DECODING = "thinking", "probe_test", "qwen-precise"
FULL_IDS_FILE = "runs/r2-capcheck/gen_ids.txt"  # the cluster command's relative path
# Written by lane A: scripts/sampledcheck.py cheap-ids --sample-dir runs/r2-capcheck --out-dir runs/r2-sampled
CHEAP_IDS_FILE = "runs/r2-sampled/cheap_ids.txt"
RERUN_IDS_FILE = "runs/r2-sampled/rerun_ids.txt"
FULL_ITEMS, CHEAP_ITEMS, RERUN_ITEMS = 629, 16, 32
GUARD_MARGIN_SECONDS = 1_800  # the checks before the first command, and slack

# The long setting (rows 43 and 45). Deadlines per command: the greedy 32,768 run took about
# 18 minutes per 64 items.
THINKING_CAP, MAX_MODEL_LEN = 32_768, 49_152
BATCH_ITEMS, RERUN_BATCH_ITEMS = 64, 32
DRAWS = (1, 2, 3)
OUT_PREFIX = "r2-mon-q35-9b-sampled"
CHEAP_SECONDS, DRAW_SECONDS, RERUN_SECONDS = 3_600, 5 * 3_600, 3_600

# The short setting (row 46). Deadlines per command, set by the lead for row 46: 1.5 hours for a
# draw on the 629 items, half an hour for a cheap draw or the rerun.
SHORT_THINKING_CAP, SHORT_MAX_MODEL_LEN = 4_096, 16_384
SHORT_BATCH_ITEMS, SHORT_RERUN_BATCH_ITEMS = 256, 64  # 256: the batches of the greedy reference run
SHORT_DRAWS = (1, 2, 3, 4, 5)
SHORT_OUT_PREFIX = "r2-mon-q35-9b-sampled4k"
SHORT_CHEAP_SECONDS, SHORT_DRAW_SECONDS, SHORT_RERUN_SECONDS = 1_800, 5_400, 1_800

_DRAWS = re.compile(r"^[1-9](?:,[1-9])*$")


class PodRunError(cr.CloudRunError):
    """The pod run would differ from the plan or the cluster job, or an input is malformed."""


@dataclass(frozen=True)
class Setting:
    """The fixed values of one DECISIONS row."""

    name: str
    thinking_cap: int
    max_model_len: int
    batch_items: int
    rerun_batch_items: int
    draws: tuple[int, ...]
    out_prefix: str
    cheap_seconds: float
    draw_seconds: float
    rerun_seconds: float


LONG = Setting("long", THINKING_CAP, MAX_MODEL_LEN, BATCH_ITEMS, RERUN_BATCH_ITEMS, DRAWS,
               OUT_PREFIX, CHEAP_SECONDS, DRAW_SECONDS, RERUN_SECONDS)
SHORT = Setting("short", SHORT_THINKING_CAP, SHORT_MAX_MODEL_LEN, SHORT_BATCH_ITEMS,
                SHORT_RERUN_BATCH_ITEMS, SHORT_DRAWS, SHORT_OUT_PREFIX, SHORT_CHEAP_SECONDS,
                SHORT_DRAW_SECONDS, SHORT_RERUN_SECONDS)
CHEAP, FULL = "cheap", "full"
# plan name: (its setting, its kind)
PLAN_TABLE: dict[str, tuple[Setting, str]] = {
    "cheap": (LONG, CHEAP), "full": (LONG, FULL),
    "cheap4k": (SHORT, CHEAP), "full4k": (SHORT, FULL)}
PLANS = tuple(PLAN_TABLE)


@dataclass(frozen=True)
class Command:
    out_name: str
    draw: int
    ids_file: str
    items: int
    batch_items: int
    seconds: float
    thinking_cap: int
    max_model_len: int


def plan_setting(plan: str) -> tuple[Setting, str]:
    """(the setting, "cheap" or "full") of a plan."""
    if plan not in PLAN_TABLE:
        raise PodRunError(f"plan {plan!r}: use one of {PLANS}")
    return PLAN_TABLE[plan]


def plan_draws(plan: str) -> tuple[int, ...]:
    """Every draw a plan may run: 1 to 3 for the long plans, 1 to 5 for the short ones."""
    return plan_setting(plan)[0].draws


def plan_commands(plan: str, draws: Sequence[int] | None = None) -> tuple[Command, ...]:
    """The fixed commands of a plan, limited to ``draws`` (all of the plan's when None); the
    rerun goes with draw 1."""
    setting, kind = plan_setting(plan)
    chosen_draws = setting.draws if draws is None else tuple(draws)
    if (not chosen_draws or len(set(chosen_draws)) != len(chosen_draws)
            or any(d not in setting.draws for d in chosen_draws)):
        raise PodRunError(f"draws {list(chosen_draws)}: give distinct draws out of "
                          f"{list(setting.draws)} for plan {plan}")
    chosen = sorted(chosen_draws)
    prefix = setting.out_prefix

    def command(out: str, draw: int, ids: str, items: int, batch: int, seconds: float) -> Command:
        return Command(out, draw, ids, items, batch, seconds, setting.thinking_cap,
                       setting.max_model_len)

    if kind == CHEAP:
        return tuple(command(f"{prefix}-cheap-d{d}", d, CHEAP_IDS_FILE, CHEAP_ITEMS,
                             setting.batch_items, setting.cheap_seconds) for d in chosen)
    out = [command(f"{prefix}-d{d}", d, FULL_IDS_FILE, FULL_ITEMS, setting.batch_items,
                   setting.draw_seconds) for d in chosen]
    if 1 in chosen:
        out.append(command(f"{prefix}-d1-rerun", 1, RERUN_IDS_FILE, RERUN_ITEMS,
                           setting.rerun_batch_items, setting.rerun_seconds))
    return tuple(out)


def min_guard_hours(commands: Sequence[Command]) -> float:
    """The guard must outlast every command's deadline plus the margin."""
    return (sum(c.seconds for c in commands) + GUARD_MARGIN_SECONDS) / 3600


def run_id_prefix(plan: str, draws: Sequence[int]) -> str:
    return f"{plan}-{''.join(map(str, draws))}-"


def parse_draws(text: str, allowed: Sequence[int] = DRAWS) -> tuple[int, ...]:
    """'1,3' as (1, 3); every draw once, out of ``allowed`` (a plan's draws, plan_draws)."""
    if not _DRAWS.match(text):
        raise PodRunError(f"draws {text!r}: write them as 1,2,3")
    draws = [int(part) for part in text.split(",")]
    if len(set(draws)) != len(draws) or any(d not in allowed for d in draws):
        raise PodRunError(f"draws {text!r}: each of {list(allowed)} at most once")
    return tuple(sorted(draws))


def monitor_argv(python: str, root: str, command: Command, revision: str) -> list[str]:
    """monitor_local.sbatch's command (its fixed part, then the EXTRA arguments of the cap
    check's longer arm in the same order, with the command's cap, window and batch size), then
    the sampled options."""
    if cr.read_revision(revision) != PINNED_REVISION:
        raise PodRunError(f"revision {revision} is not the pinned {PINNED_REVISION}")
    return [python, f"{root}/code/scripts/run_monitor_local.py",
            "--labels-dir", f"{root}/runs/{LABEL_RUN}", "--pool", f"{root}/{POOL_FILE}",
            "--out-dir", f"{root}/runs/{command.out_name}", "--model", MODEL,
            "--revision", revision, "--mode", MODE,
            "--splits", SPLITS, "--gen-ids-file", command.ids_file,
            "--thinking-cap", str(command.thinking_cap),
            "--max-model-len", str(command.max_model_len),
            "--batch-items", str(command.batch_items),
            "--decoding", DECODING, "--draw", str(command.draw)]


def settings_of(command: Command) -> dict[str, Any]:
    """The settings part of a run record: the values the command actually used."""
    return {"model": MODEL, "mode": MODE, "splits": SPLITS, "decoding": DECODING,
            "draw": command.draw, "thinking_cap": command.thinking_cap,
            "max_model_len": command.max_model_len, "batch_items": command.batch_items,
            "gen_ids_file": command.ids_file, "items": command.items,
            "deadline_seconds": command.seconds}
