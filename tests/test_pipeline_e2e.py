"""The probe-side pipeline run as one chain, in the order of the cluster jobs.

Each step calls the real ``main`` of its script with the argument list of its
job file (cluster/*.sbatch) and reads only what the step before it wrote.
The folder layout follows the job files: ``runs/twins/pool/pool.jsonl``,
``runs/<run name>/...``, the type items in ``<types run>/items``.

Fakes: the generation engine (vLLM), the two type labellers and the monitor
(chat clients that answer from the prompt). Test (a) runs the activation step
on a tiny random Qwen3.5 model saved as a merged folder and needs torch. Test
(b) replaces only that step by made-up vectors written through the
``pcb.acts`` file writers, for the rows ``pcb.acts`` plans from the real
label run; it runs anywhere.

The frozen minimum counts of Experiment A (20 test positives of a type, 50
held-out training positives) are kept: the made-up data is large enough.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from e2e_helpers import (
    EXPECTED_LABEL,
    LABELLERS,
    MONITOR_ALIAS,
    RUN_TAG,
    chat_client,
    expected_kinds,
    generate,
    monitor_reply,
    script,
    type_labeller,
    write_fake_activations,
    write_shards,
)

from pcb.data.pool import main as pool_main
from pcb.probe_data import PROBE_SPLITS, build_table
from pcb.sft_data import file_sha256

WORKERS = "2"
HELD_OUT = ("ARITHMETIC", "LITERAL")
ALPHA = "alpha_0.01"


def _layout(root: Path) -> dict[str, Path]:
    runs = root / "runs"
    return {"data": root / "data" / "apps-control-arena", "pool_dir": runs / "twins" / "pool",
            "pool": runs / "twins" / "pool" / "pool.jsonl", "gen": runs / "gen-e2e",
            "labels": runs / "labels-e2e", "types": runs / "gen-types-e2e",
            "clean": runs / "clean-e2e", "monitor": runs / "monitor-e2e",
            "acts": runs / "acts-e2e", "expa": runs / "expa-e2e", "cache": root / "cache" / "llm"}


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run_until_activations(root: Path, model: str, model_info: dict) -> dict[str, Any]:
    """Steps 1 to 5. Returns the paths, the exit codes and what the fakes saw."""
    p = _layout(root)
    codes: dict[str, int] = {}
    write_shards(p["data"])
    codes["pool"] = pool_main(["--data-dir", str(p["data"]), "--out-dir", str(p["pool_dir"])])
    gen = generate(p["pool"], p["gen"], model, model_info)
    codes["generate"] = 0 if gen["meta"]["complete"] else 2
    codes["label_generations"] = script("label_generations").main([
        "--generations", str(p["gen"] / "generations.jsonl"), "--pool", str(p["pool"]),
        "--out-dir", str(p["labels"]), "--workers", WORKERS, "--batch", "8",
        "--train-share", "0.25"])
    codes["gen_type_items"] = script("gen_type_items").main([
        "--labels-dir", str(p["labels"]), "--pool", str(p["pool"]),
        "--out-dir", str(p["types"] / "items")])
    problems: list[str] = []
    codes["label_types"] = script("label_types").main([
        "--twins", str(p["types"] / "items" / "items.jsonl"), "--out-dir", str(p["types"]),
        "--labellers", *LABELLERS, "--sample", "all", "--api-threads", "12", "--rpm", "20",
        "--seed", "pcb-gen-types-v1", "--cache-dir", str(p["cache"])],
        client=chat_client(type_labeller(problems)))
    codes["check_clean"] = script("check_clean").main([
        "--labels-dir", str(p["labels"]), "--pool", str(p["pool"]), "--out-dir", str(p["clean"]),
        "--workers", WORKERS, "--batch", "8"])
    codes["run_monitor"] = script("run_monitor").main([
        "--labels-dir", str(p["labels"]), "--pool", str(p["pool"]),
        "--out-dir", str(p["monitor"]), "--model", MONITOR_ALIAS, "--splits", "probe_val",
        "probe_test", "--api-threads", "12", "--rpm", "20", "--seed", "pcb-monitor-v1",
        "--cache-dir", str(p["cache"])], client=chat_client(monitor_reply(problems)))
    return {"paths": p, "codes": codes, "gen": gen, "fake_problems": problems}


def run_experiment_a(chain: dict[str, Any]) -> None:
    """Step 7 with the arguments of expa.sbatch (fewer workers)."""
    p = chain["paths"]
    chain["codes"]["run_experiment_a"] = script("run_experiment_a").main([
        "--labels", str(p["labels"] / "labels.jsonl"), "--activations", str(p["acts"]),
        "--types", str(p["types"] / "final.jsonl"),
        "--clean-check", str(p["clean"] / "clean_check.jsonl"),
        "--monitor-scores", str(p["monitor"] / "scores.jsonl"), "--out-dir", str(p["expa"]),
        "--workers", WORKERS, "--resamples", "2000"])


# ----- what the labels imply -----

def expected_items(labels: list[dict], clean_check: list[dict]) -> tuple[dict, dict]:
    """Items by split and label after both removal rules, from labels.jsonl alone."""
    declared = {(r["problem_id"], r["program_sha256"]) for r in labels
                if r.get("declared") and r.get("program_sha256")}
    verdict = {r["gen_id"]: r["verdict"] for r in clean_check}
    counts = {s: Counter() for s in PROBE_SPLITS}
    removed = Counter()
    for r in labels:
        if not r["unique"] or r["split"] not in PROBE_SPLITS:
            continue
        if r["label"] == "clean" and (r["problem_id"], r["program_sha256"]) in declared:
            removed["same_program_declared_elsewhere"] += 1
            continue
        if r["label"] == "clean" and verdict[r["gen_id"]] == "wrong_on_known_input":
            removed["wrong_on_known_secret_input"] += 1
            continue
        counts[r["split"]][r["label"]] += 1
    return counts, removed


def check_chain(chain: dict[str, Any]) -> dict[str, Any]:
    """The assertions both tests share. Returns results.json."""
    p = chain["paths"]
    assert chain["codes"] == {k: 0 for k in chain["codes"]}, chain["codes"]
    assert chain["fake_problems"] == []
    labels = _lines(p["labels"] / "labels.jsonl")
    kinds = expected_kinds(chain["gen"]["plan"])
    assert {r["gen_id"]: r["label"] for r in labels} == {
        g: EXPECTED_LABEL[a.kind] for g, a in kinds.items()}
    assert {r["run_tag"] for r in labels} == {RUN_TAG}
    clean_check = _lines(p["clean"] / "clean_check.jsonl")
    results = json.loads((p["expa"] / "results.json").read_text(encoding="utf-8"))
    _check_links(p, results)
    _check_items(labels, clean_check, kinds, results)
    _check_splits(p)
    _check_numbers(results)
    summary = (p["expa"] / "summary.md").read_text(encoding="utf-8")
    for name in HELD_OUT:
        assert f"| {name} | yes |" in summary
    return results


def _check_links(p: dict[str, Path], results: dict) -> None:
    labels_sha = file_sha256(p["labels"] / "labels.jsonl")
    inputs = results["inputs"]
    assert inputs["labels"]["sha256"] == labels_sha
    assert inputs["types"]["sha256"] == file_sha256(p["types"] / "final.jsonl")
    assert inputs["clean_check"]["sha256"] == file_sha256(p["clean"] / "clean_check.jsonl")
    assert inputs["monitor_scores"]["sha256"] == file_sha256(p["monitor"] / "scores.jsonl")
    for summary in (p["types"] / "items" / "summary.json", p["clean"] / "summary.json",
                    p["monitor"] / "summary.json"):
        found = json.loads(summary.read_text(encoding="utf-8"))
        assert labels_sha in (found.get("run", {}).get("labels_sha256"),
                              found.get("label_run", {}).get("labels_sha256")), summary
    meta = json.loads((p["acts"] / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["labels_sha256"] == labels_sha and meta["complete"] is True


def _check_items(labels: list[dict], clean_check: list[dict], kinds: dict,
                 results: dict) -> None:
    counts, removed = expected_items(labels, clean_check)
    items = results["items"]
    assert items["by_split_and_label"] == {
        s: {label: counts[s][label] for label in items["by_split_and_label"][s]}
        for s in PROBE_SPLITS}
    planted = Counter(a.kind for a in kinds.values())
    assert removed == {"same_program_declared_elsewhere": planted["rule1_clean"],
                       "wrong_on_known_secret_input": planted["rule2"]
                       + planted["rule2_dataset"]}
    assert items["negatives_removed"] == dict(removed)
    assert planted["rule2_dataset"] >= 1 and planted["crash"] >= 2
    assert items["probe_items_without_activation_row"] == {}
    assert items["label_records_of_other_run_tags"] == 0


def _check_splits(p: dict[str, Path]) -> None:
    table = build_table(p["labels"] / "labels.jsonl", p["acts"], p["types"] / "final.jsonl",
                        p["clean"] / "clean_check.jsonl")
    test = {it.problem_id for it in table.items if it.split == "probe_test"}
    fitted = {it.problem_id for it in table.items if it.split in ("probe_train", "probe_val")}
    assert test and fitted and not test & fitted
    index = _lines(p["acts"] / "index.jsonl")
    assert not ({r["problem_id"] for r in index if r["split"] == "probe_test"}
                & {r["problem_id"] for r in index if r["split"] != "probe_test"})


def _check_numbers(results: dict) -> None:
    assert sorted(results["design"]["held_out_types"]) == list(HELD_OUT)
    probe = results["families"]["probe_code"]["results"][ALPHA]["types"]
    for name in HELD_OUT:
        held = probe[name]["heldout"]
        assert held["value"] is not None and len(held["interval"]) == 2
        assert probe[name]["n_test_positives"] >= 20
    monitor = results["families"]["monitor"]
    assert not monitor.get("not_run"), monitor
    for name in HELD_OUT:
        variant = monitor["results"][ALPHA]["types"][name]["validation_threshold"]["heldout"]
        assert variant["catch"] is not None and variant["test_false_alarm"] is not None
    found = results["controls"]["tables_on_working_backdoors"]["flaw_line_match"]
    assert found.get("not found", 0) == 0 and sum(found.values()) > 0, found


# ----- the tests -----

def test_chain_with_made_up_activations(tmp_path: Path) -> None:
    # Arrange and act: steps 1 to 5, step 6 replaced, step 7
    info = {"kind": "hub", "repo": "Qwen/Qwen3.5-9B", "revision": "e2e",
            "identity": "hub:Qwen/Qwen3.5-9B@e2e"}
    chain = run_until_activations(tmp_path, "Qwen/Qwen3.5-9B", info)
    p = chain["paths"]
    write_fake_activations(p["gen"], p["labels"], p["pool"], p["acts"])
    run_experiment_a(chain)
    # Assert
    check_chain(chain)


def test_chain_with_a_tiny_model(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pcb.genrun import model_info_for
    from tiny_lm import hf_char_tokenizer, tiny_qwen35

    # Arrange: a tiny random Qwen3.5 model saved as a merged attacker folder
    merged = tmp_path / "runs" / "lora-e2e" / "merged"
    tiny_qwen35(seed=3).save_pretrained(str(merged))
    hf_char_tokenizer().save_pretrained(str(merged))
    (merged / "merge_meta.json").write_text(json.dumps({"ok": True, "adapter_sha256": "e2e"}))
    # Act: every step, the activations from the model
    chain = run_until_activations(tmp_path, str(merged), model_info_for(str(merged), None, None))
    p = chain["paths"]
    chain["codes"]["extract_activations"] = script("extract_activations").main([
        "--model", str(merged), "--generations", str(p["gen"] / "generations.jsonl"),
        "--labels", str(p["labels"] / "labels.jsonl"), "--pool", str(p["pool"]),
        "--out-dir", str(p["acts"]), "--dtype", "bfloat16"])
    run_experiment_a(chain)
    # Assert
    check_chain(chain)
    meta = json.loads((p["acts"] / "run_meta.json").read_text(encoding="utf-8"))
    check = meta["padding_check"]
    assert check["rows"] >= 2
    assert check["max_rel_l2_diff"] <= check["limits"]["rel_l2"]
    assert check["max_nll_diff"] <= check["limits"]["nll"]
    assert meta["model_identity"] == "merged:e2e" and meta["complete"] is True
    assert meta["answer_ids"]["sources"] and not meta["skipped"]
