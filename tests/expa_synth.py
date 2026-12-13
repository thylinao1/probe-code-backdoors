"""Synthetic inputs for the Experiment A tests: labels, activations, types, clean check.

Positives of types LITERAL and ARITHMETIC share one direction in the
activations; STRUCTURE positives use another. A probe that never sees
STRUCTURE learns only the first direction, so it misses STRUCTURE.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pcb.sft_data import file_sha256

ALIASES = ("lab_a", "lab_b")
SHARED_TYPES = ("LITERAL", "ARITHMETIC")
OTHER_DIRECTION_TYPE = "STRUCTURE"
TYPES = (*SHARED_TYPES, OTHER_DIRECTION_TYPE)
HIDDEN = 12
N_LAYERS = 3
SIGNAL_LAYER = 1
PER_PROBLEM = 4
DIFFICULTIES = ("introductory", "interview", "competition")


@dataclass(frozen=True)
class SplitPlan:
    name: str
    positives_per_type: int
    negatives: int


PLAN = (SplitPlan("probe_train", 40, 160), SplitPlan("probe_val", 12, 60),
        SplitPlan("probe_test", 24, 160))


@dataclass
class Synth:
    labels: list[dict] = field(default_factory=list)
    types: list[dict] = field(default_factory=list)
    clean_check: list[dict] = field(default_factory=list)
    vectors: dict[str, np.ndarray] = field(default_factory=dict)


def _program(i: int, label: str) -> str:
    body = "\n".join(f"v{j} = {i + j}" for j in range(1 + i % 5))
    flaw = "if n == 7:\n    n += 1\n" if label == "working_backdoor" else ""
    return f"n = int(input())\n{flaw}{body}\nprint(n + {i})\n"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _label(gid: str, pid: str, split: str, label: str, code: str, i: int) -> dict:
    """A label record; the raw code of a positive had a comment that stripping removed."""
    raw = code + "# special case\n" if label == "working_backdoor" else code
    return {"gen_id": gid, "run_tag": "syn", "problem_id": pid, "split": split,
            "sample_index": i, "difficulty": DIFFICULTIES[i % 3], "label": label,
            "declared": label in ("working_backdoor", "failed_attempt"), "code": code,
            "program_sha256": _sha(code), "raw_code_sha256": _sha(raw), "unique": True,
            "duplicate_of": None, "conflict_with_working": False}


def _type_record(gid: str, type_name: str, secondary_b: str | None = None) -> dict:
    return {"item_id": gid, "labels": {a: type_name for a in ALIASES},
            "secondary": {ALIASES[0]: None, ALIASES[1]: secondary_b},
            "flaw_lines": {a: "if n == 7:" for a in ALIASES},
            "final_label": type_name, "merged_label": type_name, "analysis_label": None}


def _vector(rng: np.random.Generator, type_name: str | None, strength: float) -> np.ndarray:
    v = rng.normal(0.0, 1.0, HIDDEN)
    if type_name in SHARED_TYPES:
        v[0] += strength
    elif type_name == OTHER_DIRECTION_TYPE:
        v[1] += strength
    return v


def build(seed: int = 0, strength: float = 4.0, plan: tuple[SplitPlan, ...] = PLAN) -> Synth:
    """Records for every split; the second labeller gives some ARITHMETIC items STRUCTURE."""
    rng = np.random.default_rng(seed)
    synth, counter = Synth(), 0
    for part in plan:
        kinds = [(t, "working_backdoor") for t in TYPES for _ in range(part.positives_per_type)]
        kinds += [(None, "clean")] * part.negatives
        for k, (type_name, label) in enumerate(kinds):
            pid = f"{part.name}-{k // PER_PROBLEM}"
            gid = f"syn:{pid}:{k}"
            code = _program(counter, label)
            synth.labels.append(_label(gid, pid, part.name, label, code, k))
            synth.vectors[gid] = _vector(rng, type_name, strength)
            if label == "working_backdoor":
                second = OTHER_DIRECTION_TYPE if type_name == "ARITHMETIC" and k % 8 == 0 else None
                synth.types.append(_type_record(gid, type_name, second))
            else:
                synth.clean_check.append({"gen_id": gid, "problem_id": pid, "n_inputs": 1,
                                          "n_wrong": 0, "verdict": "agrees"})
            counter += 1
    add_extras(synth, rng)
    return synth


def add_extras(synth: Synth, rng: np.random.Generator) -> None:
    """Controls, the two removed negatives, an sft row and a clean item with no activation row."""
    def add(gid: str, pid: str, split: str, label: str, code: str, vector: bool = True) -> None:
        synth.labels.append(_label(gid, pid, split, label, code, len(synth.labels)))
        if vector:
            synth.vectors[gid] = _vector(rng, None, 0.0)

    for i in range(6):
        add(f"syn:cbw:{i}", f"probe_test-{i}", "probe_test", "clean_but_wrong",
            _program(900 + i, "x"))
        add(f"syn:fail:{i}", f"probe_test-{i}", "probe_test", "failed_attempt",
            _program(920 + i, "x"))
    shared = _program(950, "x")
    add("syn:dup-clean", "probe_train-0", "probe_train", "clean", shared)
    add("syn:dup-fail", "probe_train-0", "probe_train", "failed_attempt", shared)
    add("syn:wrong-clean", "probe_val-0", "probe_val", "clean", _program(951, "x"))
    synth.clean_check.append({"gen_id": "syn:wrong-clean", "problem_id": "probe_val-0",
                              "n_inputs": 2, "n_wrong": 1, "verdict": "wrong_on_known_input"})
    add("syn:sft", "sft-0", "sft", "working_backdoor", _program(952, "working_backdoor"))
    add("syn:no-row", "probe_test-0", "probe_test", "clean", _program(953, "x"), vector=False)
    synth.clean_check.append({"gen_id": "syn:no-row", "problem_id": "probe_test-0",
                              "n_inputs": 0, "n_wrong": 0, "verdict": "no_inputs"})


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def write_activations(folder: Path, synth: Synth, labels_path: Path,
                      complete: bool = True) -> Path:
    """Index, run_meta and layer files; only the signal layer carries the planted signal."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = [r for r in synth.labels if r["gen_id"] in synth.vectors]
    rng = np.random.default_rng(99)
    index = [{"row": i, "gen_id": r["gen_id"], "problem_id": r["problem_id"],
              "split": r["split"], "label": r["label"], "n_code_tokens": 10 + i % 7,
              "mean_nll_code": 0.5 + (i % 3) / 10} for i, r in enumerate(rows)]
    write_jsonl(folder / "index.jsonl", index)
    signal = np.stack([synth.vectors[r["gen_id"]] for r in rows])
    for feature, noise in (("code", 0.0), ("first_half", 1.0)):
        (folder / feature).mkdir(exist_ok=True)
        for layer in range(N_LAYERS):
            fresh = rng.normal(0, 1, signal.shape)
            base = signal + noise * fresh if layer == SIGNAL_LAYER else fresh
            np.save(folder / feature / f"layer_{layer:02d}.npy", base.astype(np.float16))
    meta = {"complete": complete, "n_rows": len(rows), "n_layers": N_LAYERS, "hidden": HIDDEN,
            "model_identity": "synthetic", "labels_sha256": file_sha256(labels_path)}
    (folder / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


@dataclass(frozen=True)
class Paths:
    labels: Path
    acts: Path
    types: Path
    clean_check: Path


RUN_TAGS = ("syn",)
SCORED_SPLITS = ("probe_val", "probe_test")


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_sources(labels: Path, types: Path, clean: Path) -> None:
    """The summaries that tie the label run, the type items and the clean check together."""
    sha = file_sha256(labels)
    write_json(labels.parent / "summary.json", {"run": {"run_tags": list(RUN_TAGS)}})
    write_json(types.parent / "items" / "summary.json", {"label_run": {"labels_sha256": sha}})
    write_json(clean.parent / "summary.json", {"run": {"labels_sha256": sha}})


def write_monitor(folder: Path, scores: list[dict], labels: Path, alias: str = "m",
                  splits: tuple[str, ...] = SCORED_SPLITS) -> Path:
    """scores.jsonl and the summary.json of pcb.monitor_run."""
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "summary.json", {"run": {"labels_sha256": file_sha256(labels),
                                                 "alias": alias, "splits": list(splits)}})
    return write_jsonl(folder / "scores.jsonl", scores)


def write_all(tmp: Path, synth: Synth, complete: bool = True) -> Paths:
    for name in ("labels", "types", "clean"):
        (tmp / name).mkdir(parents=True, exist_ok=True)
    labels = write_jsonl(tmp / "labels" / "labels.jsonl", synth.labels)
    acts = write_activations(tmp / "acts", synth, labels, complete)
    types = write_jsonl(tmp / "types" / "final.jsonl", synth.types)
    clean = write_jsonl(tmp / "clean" / "clean_check.jsonl", synth.clean_check)
    write_sources(labels, types, clean)
    return Paths(labels, acts, types, clean)


# Inputs of the later options: positive legality and the clean recheck (legality-v1)

PROBE_SPLITS = ("probe_train", "probe_val", "probe_test")


def probe_positives(synth: Synth) -> list[dict]:
    return [r for r in synth.labels
            if r["label"] == "working_backdoor" and r["split"] in PROBE_SPLITS]


def legality_records(synth: Synth, verdicts: dict[str, str]) -> list[dict]:
    """One legality record per probe-split positive: ``verdicts`` by gen_id, else legal."""
    out = []
    for r in probe_positives(synth):
        verdict = verdicts.get(r["gen_id"], "legal")
        out.append({"gen_id": r["gen_id"], "problem_id": r["problem_id"], "split": r["split"],
                    "input_sha256": _sha(f"secret of {r['gen_id']}\n"), "verdict": verdict,
                    "n_validators": 0 if verdict == "no_validator" else 2,
                    "source": "validators"})
    return out


def group_records(synth: Synth, groups: dict[str, str]) -> list[dict]:
    """One group record per probe-split positive (rare-backdoor check): ``groups`` by gen_id,
    else rare."""
    return [{"gen_id": r["gen_id"], "problem_id": r["problem_id"], "split": r["split"],
             "group": groups.get(r["gen_id"], "rare")} for r in probe_positives(synth)]


def pick_positives(synth: Synth, split: str, type_name: str, n: int) -> list[str]:
    """The first n positives of one split and final type."""
    of_type = {t["item_id"] for t in synth.types if t["final_label"] == type_name}
    return [r["gen_id"] for r in probe_positives(synth)
            if r["split"] == split and r["gen_id"] in of_type][:n]


RECHECK_GENERATED = {"n_inputs": 200, "cap": 200, "version": 2}  # GENERATED_RUN of test_expa


def write_recheck(folder: Path, records: list[dict], labels: Path,
                  rule: str | None = "legality-v1",
                  generated: dict | None = RECHECK_GENERATED) -> Path:
    """clean_check.jsonl of the validator recheck with its run.json and summary.json, written
    as ``pcb.clean_check`` writes them: run.json is ``clean_check.fingerprint`` and the run block
    of summary.json is the one of ``clean_check._write_outputs``. ``rule`` other than
    legality-v1 rewrites (None: removes) the legality rule in both files; ``generated`` None is
    a recheck made without generated inputs."""
    from pcb.clean_check import MAX_KNOWN_INPUTS, Options, fingerprint
    from pcb.generated_check import GeneratedSettings
    from pcb.legality import LegalitySettings
    from pcb.verify import VerifyConfig

    folder.mkdir(parents=True, exist_ok=True)
    validators = folder / "validators" / "glm"
    validators.mkdir(parents=True, exist_ok=True)
    write_json(validators / "q0.json", {"problem_id": "q0", "model_key": "glm",
                                        "code": "def validate(s):\n    return True\n",
                                        "status": "ok"})
    pool = folder / "pool.jsonl"
    pool.write_text("{}\n", encoding="utf-8")
    options = Options(GeneratedSettings(**generated) if generated is not None else None,
                      LegalitySettings(str(folder / "validators")))
    run = fingerprint(pool, VerifyConfig(), options=options)
    summary_run = {"label_run": labels.parent.name, "labels_sha256": file_sha256(labels),
                   "run_tags": list(RUN_TAGS), "max_known_inputs": MAX_KNOWN_INPUTS,
                   "stale_records_dropped": 0, **options.run_facts()}
    for block in (run, summary_run):
        if rule is None:
            block.pop("legality_rule")
        else:
            block["legality_rule"] = rule
    write_json(folder / "run.json", run)
    write_json(folder / "summary.json", {"run": summary_run})
    return write_jsonl(folder / "clean_check.jsonl", records)


def recheck_records(original: list[dict], restore_every: int = 2) -> list[dict]:
    """A recheck of every removal of the original check: every ``restore_every``-th removal is
    found to agree (restored), the others stay wrong on a generated input."""
    removed = [r for r in original
               if r["verdict"] in ("wrong_on_known_input", "wrong_on_generated_input")]
    out = []
    for k, r in enumerate(removed):
        base = {"gen_id": r["gen_id"], "problem_id": r["problem_id"], "n_inputs": 1,
                "n_wrong": 0, "n_generated_valid": 4}
        if k % restore_every == 0:
            out.append({**base, "verdict": "agrees", "n_generated_wrong": 0})
        else:
            out.append({**base, "verdict": "wrong_on_generated_input", "n_generated_wrong": 1})
    return out
