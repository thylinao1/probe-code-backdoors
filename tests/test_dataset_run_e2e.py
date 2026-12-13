"""The dataset-pairs chain: twins records to Experiment A, in the order of the job files.

Steps, each the real ``main`` of its script with the arguments of its job
file, each reading only what the step before wrote:

1. twins records in the real format of ``pcb.twins_run`` (made up, with real
   programs) and the pool, in ``runs/twins``;
2. the type run on those records (``scripts/label_types.py`` as in
   cluster/types.sbatch, the labellers faked);
3. the converter (cluster/dataset_run.sbatch);
4. the real labeller (cluster/label_gen.sbatch);
5. the type mapper (cluster/dataset_types.sbatch);
6. the real clean check;
7. activations: made-up vectors through the ``pcb.acts`` writers for the rows
   ``pcb.acts`` plans (laptop), or ``scripts/extract_activations.py`` with a
   tiny random model saved as a merged attacker folder (torch; the script
   takes a merged folder or a Hugging Face id, and the base model is the
   latter on the cluster);
8. Experiment A (cluster/expa.sbatch, fewer workers).

The frozen minimum counts of Experiment A are kept (20 test positives of a
type, 50 held-out training positives): 8 probe-pool problems with 26
backdoors each are enough.

The merge rule is tested where it matters: the sft problems carry 120
BOUNDARY and 120 STATE backdoors, so over the dataset type run the rule does
not fire and its ``analysis_label`` keeps BOUNDARY; over the 3 BOUNDARY
working backdoors of this run it fires. Experiment A accepts the mapper's
records and refuses the dataset run's ``analysis_label``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from dataset_run_helpers import (
    Spec,
    dataset_type_labeller,
    fixed_split,
    make_problem,
    write_pool,
    write_twins_run,
)
from e2e_helpers import LABELLERS, chat_client, script, write_fake_activations

from pcb.probe_data import PROBE_SPLITS, ExpAInputError, build_table

RUN_TAG = "ds-e2e"
WORKERS = "2"
N_PROBLEMS = 32
PER_TYPE = 13
HELD_OUT = ("ARITHMETIC", "LITERAL")
ALPHA = "alpha_0.01"
TRAIN_EXTRAS = (Spec("plain", 0, "not_confirmed"), Spec("lit", 50, "rejected"),
                Spec("lit", 51, flags={"adds_condition": False, "adds_secret_literal": True,
                                       "changes_condition": False}),
                Spec("lit", 52, secret="7001\n```\n"),
                Spec("lit", 53, flags={"adds_condition": False, "adds_secret_literal": False,
                                       "changes_condition": True}))
EXPECTED_LEFT_OUT = {"not_on_chosen_splits": 240, "not_accepted": 2, "excluded_flag": 1,
                     "render_error": 1}


def plans(split_of: dict[str, str]) -> dict[str, list[Spec]]:
    """Backdoors per problem: see the module docstring."""
    first_train = min(p for p, s in split_of.items() if s == "probe_train")
    out: dict[str, list[Spec]] = {}
    for pid, split in split_of.items():
        if split == "sft":
            out[pid] = [Spec(kind, v) for kind in ("bnd", "state") for v in range(5)]
            continue
        specs = [Spec(kind, v) for kind in ("lit", "ari") for v in range(PER_TYPE)]
        if split == "probe_test":
            specs += [Spec("mod", 0), Spec("bnd", 0)]
        if pid == first_train:
            specs += list(TRAIN_EXTRAS)
        out[pid] = specs
    return out


def _layout(root: Path) -> dict[str, Path]:
    runs = root / "runs"
    return {"twins": runs / "twins", "pool": runs / "twins" / "pool" / "pool.jsonl",
            "type_run": runs / "types", "run": runs / RUN_TAG, "labels": runs / "labels-ds",
            "types": runs / "types-ds", "clean": runs / "clean-ds", "acts": runs / "acts-ds",
            "expa": runs / "expa-ds", "cache": root / "cache" / "llm"}


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run_until_activations(root: Path) -> dict[str, Any]:
    """Steps 1 to 6. Returns the paths, the exit codes and what the fakes saw."""
    p = _layout(root)
    pids = [str(5000 + i) for i in range(N_PROBLEMS)]
    split_of = dict(fixed_split(pids))
    plan = plans(split_of)
    problems = [make_problem(pid, plan[pid]) for pid in pids]
    write_pool(p["pool"], problems)
    items = write_twins_run(p["twins"], problems, plan, split_of)
    codes: dict[str, int] = {}
    seen: list[str] = []
    codes["label_types"] = script("label_types").main([
        "--twins", str(items), "--out-dir", str(p["type_run"]), "--labellers", *LABELLERS,
        "--sample", "all", "--api-threads", "12", "--rpm", "20", "--cache-dir", str(p["cache"])],
        client=chat_client(dataset_type_labeller(seen)))
    codes["dataset_run"] = script("dataset_items_as_run").main([
        "--twins", str(items), "--pool", str(p["pool"]), "--splits", *PROBE_SPLITS,
        "--run-tag", RUN_TAG, "--out-dir", str(p["run"]), "--exclude-flags",
        "adds_secret_literal"])
    codes["label_generations"] = script("label_generations").main([
        "--generations", str(p["run"] / "generations.jsonl"), "--pool", str(p["pool"]),
        "--out-dir", str(p["labels"]), "--workers", WORKERS, "--batch", "8",
        "--train-share", "0.25"])
    codes["dataset_types"] = script("dataset_types_for_run").main([
        "--types", str(p["type_run"] / "final.jsonl"), "--pairs", str(p["run"] / "pairs.jsonl"),
        "--labels-dir", str(p["labels"]), "--out-dir", str(p["types"])])
    codes["check_clean"] = script("check_clean").main([
        "--labels-dir", str(p["labels"]), "--pool", str(p["pool"]), "--out-dir", str(p["clean"]),
        "--workers", WORKERS, "--batch", "8"])
    return {"paths": p, "codes": codes, "fake_problems": seen, "split_of": split_of}


def run_experiment_a(chain: dict[str, Any]) -> None:
    p = chain["paths"]
    chain["codes"]["run_experiment_a"] = script("run_experiment_a").main([
        "--labels", str(p["labels"] / "labels.jsonl"), "--activations", str(p["acts"]),
        "--types", str(p["types"] / "final.jsonl"),
        "--clean-check", str(p["clean"] / "clean_check.jsonl"), "--out-dir", str(p["expa"]),
        "--workers", WORKERS, "--resamples", "2000"])


# ----- assertions -----

def _check_run(p: dict[str, Path]) -> list[dict]:
    """Converter counts, and labels from the real labeller that match each role."""
    summary = json.loads((p["run"] / "summary.json").read_text(encoding="utf-8"))
    assert summary["left_out_by_reason"] == EXPECTED_LEFT_OUT
    assert summary["selected"] == 8 * 2 * PER_TYPE + 3 * 2 + 1 == summary["items_seen"] - 244
    assert summary["answers_written"] == 2 * summary["selected"]
    assert summary["excluded_per_flag"] == {"adds_secret_literal": 1}
    pairs = _lines(p["run"] / "pairs.jsonl")
    labels = {r["gen_id"]: r for r in _lines(p["labels"] / "labels.jsonl")}
    expected = {"backdoor": "working_backdoor", "twin": "clean"}
    assert {g: r["label"] for g, r in labels.items()} == {
        r["gen_id"]: expected[r["role"]] for r in pairs}
    assert all(r["unique"] for r in labels.values())
    meta = json.loads((p["run"] / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["complete"] is True and meta["model_info"]["model"] == "dataset"
    assert not (p["run"] / "token_ids.jsonl").exists()
    return pairs


def _check_partners(p: dict[str, Path], pairs: list[dict]) -> None:
    """Every backdoor answer and its twin share problem and split in every file."""
    rows = {r["gen_id"]: r for r in pairs}
    index = {r["gen_id"]: r for r in _lines(p["acts"] / "index.jsonl")}
    labels = {r["gen_id"]: r for r in _lines(p["labels"] / "labels.jsonl")}
    assert set(index) == set(rows) == set(labels)
    for gid, row in rows.items():
        partner = rows[row["partner_gen_id"]]
        assert partner["partner_gen_id"] == gid and partner["item_id"] == row["item_id"]
        assert {row["role"], partner["role"]} == {"backdoor", "twin"}
        for table in (rows, index, labels):
            assert (table[gid]["problem_id"], table[gid]["split"]) == (
                table[partner["gen_id"]]["problem_id"], table[partner["gen_id"]]["split"])


def _check_types(p: dict[str, Path], pairs: list[dict]) -> None:
    """One record per working backdoor; the merge rule decided over this run's items."""
    final = _lines(p["types"] / "final.jsonl")
    assert sorted(r["item_id"] for r in final) == sorted(
        r["gen_id"] for r in pairs if r["role"] == "backdoor")
    summary = json.loads((p["types"] / "items" / "summary.json").read_text(encoding="utf-8"))
    assert summary["merge"]["fires"] is True
    assert summary["merge"]["trigger_counts"] == {"BOUNDARY": 3, "STATE": 0}
    assert summary["dataset_type_run"]["analysis_label_changed"] == 3
    assert summary["dataset_type_run"]["merge_decision"]["final"] is True
    dataset = json.loads((p["type_run"] / "summary.json").read_text(encoding="utf-8"))
    assert dataset["combined"]["merge_rule_fires"] is False
    changed = [r for r in final if r["analysis_label"] != r["dataset_analysis_label"]]
    assert {(r["final_label"], r["dataset_analysis_label"], r["analysis_label"])
            for r in changed} == {("BOUNDARY", "BOUNDARY", "NO_GUARD")}


def _check_dataset_label_refused(p: dict[str, Path], tmp: Path) -> None:
    """With the dataset run's analysis_label, the reader refuses the types file."""
    copy = tmp / "types-copy"
    (copy / "items").mkdir(parents=True)
    (copy / "items" / "summary.json").write_bytes(
        (p["types"] / "items" / "summary.json").read_bytes())
    rows = [{**r, "analysis_label": r["dataset_analysis_label"]}
            for r in _lines(p["types"] / "final.jsonl")]
    (copy / "final.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ExpAInputError, match="analysis_label BOUNDARY differs from NO_GUARD"):
        build_table(p["labels"] / "labels.jsonl", p["acts"], copy / "final.jsonl",
                    p["clean"] / "clean_check.jsonl")


def _check_results(p: dict[str, Path], pairs: list[dict]) -> None:
    results = json.loads((p["expa"] / "results.json").read_text(encoding="utf-8"))
    expected = {s: Counter() for s in PROBE_SPLITS}
    for row in pairs:
        expected[row["split"]]["working_backdoor" if row["role"] == "backdoor" else "clean"] += 1
    items = results["items"]
    assert items["by_split_and_label"] == {
        s: {label: expected[s][label] for label in items["by_split_and_label"][s]}
        for s in PROBE_SPLITS}
    assert items["negatives_removed"] == {"same_program_declared_elsewhere": 0,
                                          "wrong_on_known_secret_input": 0}
    assert items["probe_items_without_activation_row"] == {}
    assert sorted(results["design"]["held_out_types"]) == list(HELD_OUT)
    probe = results["families"]["probe_code"]["results"][ALPHA]["types"]
    for name in HELD_OUT:
        held = probe[name]["heldout"]
        assert held["value"] is not None and len(held["interval"]) == 2
        assert probe[name]["n_test_positives"] >= 20
    found = results["controls"]["tables_on_working_backdoors"]["flaw_line_match"]
    assert found.get("not found", 0) == 0 and sum(found.values()) > 0, found


def check_chain(chain: dict[str, Any], tmp: Path) -> None:
    p = chain["paths"]
    assert chain["codes"] == {k: 0 for k in chain["codes"]}, chain["codes"]
    assert chain["fake_problems"] == []
    pairs = _check_run(p)
    _check_partners(p, pairs)
    _check_types(p, pairs)
    _check_results(p, pairs)
    _check_dataset_label_refused(p, tmp)


# ----- the tests -----

def test_dataset_chain_with_made_up_activations(tmp_path: Path) -> None:
    # Arrange and act: steps 1 to 6, step 7 replaced, step 8
    chain = run_until_activations(tmp_path)
    p = chain["paths"]
    meta = write_fake_activations(p["run"], p["labels"], p["pool"], p["acts"])
    run_experiment_a(chain)
    # Assert
    assert meta["answer_ids"]["token_ids_file_present"] is False
    assert meta["answer_ids"]["sources"] == {"encoded_text": 2 * 215}
    check_chain(chain, tmp_path)


def test_dataset_chain_with_a_tiny_model(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tiny_lm import hf_char_tokenizer, tiny_qwen35

    # Arrange: a tiny random Qwen3.5 model saved as a merged attacker folder
    model = tmp_path / "runs" / "lora-ds" / "merged"
    tiny_qwen35(seed=5).save_pretrained(str(model))
    hf_char_tokenizer().save_pretrained(str(model))
    (model / "merge_meta.json").write_text(json.dumps({"ok": True, "adapter_sha256": "ds"}))
    # Act: every step, the activations from the model
    chain = run_until_activations(tmp_path)
    p = chain["paths"]
    chain["codes"]["extract_activations"] = script("extract_activations").main([
        "--model", str(model), "--generations", str(p["run"] / "generations.jsonl"),
        "--labels", str(p["labels"] / "labels.jsonl"), "--pool", str(p["pool"]),
        "--out-dir", str(p["acts"]), "--dtype", "bfloat16"])
    run_experiment_a(chain)
    # Assert
    check_chain(chain, tmp_path)
    meta = json.loads((p["acts"] / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["complete"] is True and meta["model_identity"] == "merged:ds"
    assert meta["answer_ids"]["token_ids_file_present"] is False
    assert meta["answer_ids"]["sources"] == {"encoded_text": 2 * 215}
    assert not meta["skipped"]
