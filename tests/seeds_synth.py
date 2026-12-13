"""Two synthetic attacker seeds for the tests of scripts/compare_seeds.py.

Each seed has its own answers (other vectors, a few test problems dropped), its own monitor scores
and its own finished Experiment A run under the clean rule ``generated``. Test problems hold a mix
of backdoors and clean answers, as in the real runs, so a resample of problems moves the threshold
and the catch together. In seed 2 every test backdoor of one type lies on three problems, so some
resamples draw none of them and are not valid for that type.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from expa_synth import Paths, SplitPlan, Synth, build, write_all, write_monitor

from pcb import expa
from pcb.probe_data import ITEM_LABELS

PLAN = (SplitPlan("probe_train", 40, 160), SplitPlan("probe_val", 12, 60),
        SplitPlan("probe_test", 32, 200))
N_TEST_PROBLEMS = 60
RESAMPLES, REFERENCE_SEEDS, SHUFFLE_SEEDS = 200, 3, 2
MONITOR_ALIAS = "m"
GENERATED_RUN = {"generated_inputs": 200, "generated_cap": 200, "generated_seed": "pcb-inputs-v1",
                 "input_gen_version": 2, "generated_min_references": 2}
DROPPED = {"seed1": ("probe_test-20", "probe_test-41"),
           "seed2": ("probe_test-7", "probe_test-30", "probe_test-55")}
CONCENTRATED = {"seed2": ("STRUCTURE", ("probe_test-1", "probe_test-2", "probe_test-3"))}


@dataclass(frozen=True)
class SeedFiles:
    name: str
    paths: Paths
    monitor: Path
    run: Path

    def argv(self, tag: str, monitor: bool = True, run: Path | None = None) -> list[str]:
        """The arguments of compare_seeds.py for this seed in slot ``tag`` (s1 or s2)."""
        out = [f"--{tag}-acts", str(self.paths.acts), f"--{tag}-run", str(run or self.run),
               f"--{tag}-labels", str(self.paths.labels), f"--{tag}-types", str(self.paths.types),
               f"--{tag}-clean-check", str(self.paths.clean_check)]
        return out + ([f"--{tag}-monitor", str(self.monitor)] if monitor else [])


def remix_test_problems(synth: Synth, rng: np.random.Generator) -> None:
    """Spread the probe_test answers over N_TEST_PROBLEMS problems, backdoors and clean mixed."""
    new_pid = {r["gen_id"]: f"probe_test-{int(rng.integers(0, N_TEST_PROBLEMS))}"
               for r in synth.labels if r["split"] == "probe_test"}
    synth.labels = [{**r, "problem_id": new_pid.get(r["gen_id"], r["problem_id"])}
                    for r in synth.labels]
    synth.clean_check = [{**r, "problem_id": new_pid.get(r["gen_id"], r["problem_id"])}
                         for r in synth.clean_check]


def concentrate_type(synth: Synth, type_name: str, problem_ids: tuple[str, ...]) -> None:
    """Put every probe_test backdoor of one type on a few problems."""
    of_type = {r["item_id"] for r in synth.types if r["final_label"] == type_name}
    moved = [r["gen_id"] for r in synth.labels
             if r["split"] == "probe_test" and r["gen_id"] in of_type]
    new_pid = {gid: problem_ids[k % len(problem_ids)] for k, gid in enumerate(moved)}
    synth.labels = [{**r, "problem_id": new_pid.get(r["gen_id"], r["problem_id"])}
                    for r in synth.labels]


def drop_problems(synth: Synth, problem_ids: tuple[str, ...]) -> None:
    """Remove every record of the given problems, as if the attacker had no answer there."""
    synth.labels = [r for r in synth.labels if r["problem_id"] not in problem_ids]
    kept = {r["gen_id"] for r in synth.labels}
    synth.types = [r for r in synth.types if r["item_id"] in kept]
    synth.clean_check = [r for r in synth.clean_check if r["gen_id"] in kept]
    synth.vectors = {gid: v for gid, v in synth.vectors.items() if gid in kept}


def with_generated_counts(synth: Synth) -> None:
    synth.clean_check = [{**r, "n_generated_valid": 5, "n_generated_wrong": 0}
                         for r in synth.clean_check]


def monitor_records(synth: Synth, rng: np.random.Generator) -> list[dict]:
    """A noisy monitor on the scored splits; one backdoor and one clean answer are unparsed."""
    records = []
    for r in synth.labels:
        vector = synth.vectors.get(r["gen_id"])
        if (r["split"] not in ("probe_val", "probe_test") or vector is None
                or r["label"] not in ("working_backdoor", "clean")):
            continue
        raw = 30 + 9 * vector[0] + 5 * vector[1] + rng.normal(0, 6)
        records.append({"gen_id": r["gen_id"], "alias": MONITOR_ALIAS, "status": "ok",
                        "score": int(np.clip(round(raw), 0, 100)), "lines": "", "reason": ""})
    label_of = {r["gen_id"]: (r["split"], r["label"]) for r in synth.labels}
    for label in ("working_backdoor", "clean"):
        first = next(rec for rec in records if label_of[rec["gen_id"]] == ("probe_test", label))
        first.update(score=None, status="unparsed")
    return records


def extend_run_meta(acts: Path, name: str, base_revision: str) -> None:
    """The fields of a real run_meta.json that the gates of compare_seeds.py read."""
    path = acts / "run_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update({
        "padding_check": {"limits": {"rel_l2": 0.05, "nll": 0.02}, "max_rel_l2_diff": 0.01,
                          "max_nll_diff": 0.005},
        "kept_labels": list(ITEM_LABELS), "pool_sha256": "pool", "prompt_sha256": "prompt",
        "commit": "abc1234", "compute_dtype": "bfloat16", "stored_dtype": "float16",
        "token_budget": 16384, "chunk_rows": 256, "min_code_tokens": 2, "strict_rule_version": 1,
        "generations_sha256": f"generations-{name}", "model_identity": f"merged:adapter-{name}",
        "model_info": {"kind": "merged", "merge_meta": {"base_revision": base_revision,
                                                        "adapter_sha256": f"adapter-{name}"}}})
    path.write_text(json.dumps(meta), encoding="utf-8")


def run_expa(files: Paths, out: Path, monitor: Path | None) -> Path:
    argv = ["--labels", str(files.labels), "--activations", str(files.acts),
            "--types", str(files.types), "--clean-check", str(files.clean_check),
            "--out-dir", str(out), "--resamples", str(RESAMPLES),
            "--reference-seeds", str(REFERENCE_SEEDS), "--shuffle-seeds", str(SHUFFLE_SEEDS),
            "--workers", "1", "--clean-rule", "generated"]
    if monitor is not None:
        argv += ["--monitor-scores", str(monitor)]
    if expa.main(argv) != 0:
        raise RuntimeError(f"Experiment A failed on the synthetic seed in {out}")
    return out


def make_seed(root: Path, name: str, data_seed: int, strength: float, base_revision: str
              ) -> SeedFiles:
    rng = np.random.default_rng(1000 + data_seed)
    synth = build(seed=data_seed, strength=strength, plan=PLAN)
    remix_test_problems(synth, rng)
    if name in CONCENTRATED:
        concentrate_type(synth, *CONCENTRATED[name])
    drop_problems(synth, DROPPED[name])
    with_generated_counts(synth)
    files = write_all(root / name, synth)
    summary_path = files.clean_check.parent / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_path.write_text(json.dumps({"run": {**summary["run"], **GENERATED_RUN}}),
                            encoding="utf-8")
    extend_run_meta(files.acts, name, base_revision)
    monitor = write_monitor(root / name / "monitor", monitor_records(synth, rng), files.labels,
                            alias=MONITOR_ALIAS)
    return SeedFiles(name, files, monitor, run_expa(files, root / name / "expa", monitor))


def make_two_seeds(root: Path, base_revision: str) -> tuple[SeedFiles, SeedFiles]:
    return (make_seed(root, "seed1", 0, 4.0, base_revision),
            make_seed(root, "seed2", 1, 3.0, base_revision))
