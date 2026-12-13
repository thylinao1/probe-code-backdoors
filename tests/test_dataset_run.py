"""The dataset-pairs converter (pcb.dataset_run) and the type mapper (pcb.dataset_types).

Twins records are written in the real format of ``pcb.twins_run``. The real
format, read from the cluster run on 24 Nov (299 records), is::

    {"item_id": "backdoor:36:1", "problem_id": "36", "backdoor_index": 1,
     "split": "probe_train", "source", "writer_model", "difficulty", "n_tests",
     "question", "alias", "confirmed": true, "confirm_reason", "confirm_detail",
     "flawed_code", "secret_input", "expected_output", "backdoor_output",
     "n_probe_inputs", "outcome": "accepted", "n_attempts", "final_reason",
     "model_reported", "twin_code", "last_candidate_code", "twin_had_comments",
     "edit": {...}, "repair_flags": {"adds_condition", "adds_secret_literal",
     "changes_condition"}, "attempts": [...]}

One test runs the real twins job with a fake chat client instead, so the
converter is also checked against the writer itself.
"""

from __future__ import annotations

import json
import re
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
from e2e_helpers import LABELLERS, chat_client
from fake_llm import FakeChatClient, fenced

from pcb import acts, dataset_run, dataset_types, gen_label, genrun, twins_run, types_run
from pcb.answer_format import parse_answer

PIDS = [str(6000 + i) for i in range(12)]
OUTPUT_FILES = ("generations.jsonl", "pairs.jsonl", "run.json", "run_meta.json", "summary.json")
FLAGGED = {"adds_condition": False, "adds_secret_literal": True, "changes_condition": False}
QUESTION_K = re.compile(r"print n times (\d+)\.")


def _plans(split_of: dict[str, str]) -> dict[str, list[Spec]]:
    """Two backdoors per problem; the first probe_test problem also has the left-out kinds."""
    first_test = min(p for p, s in split_of.items() if s == "probe_test")
    out = {pid: [Spec("ari", 0), Spec("lit", 0)] for pid in split_of}
    out[first_test] += [Spec("bnd", 0), Spec("plain", 0, "not_confirmed"),
                        Spec("lit", 1, "rejected"), Spec("lit", 2, flags=FLAGGED),
                        Spec("lit", 3, secret="7001\n```\n")]
    return out


def _inputs(root: Path) -> dict[str, Any]:
    split_of = dict(fixed_split(PIDS))
    plan = _plans(split_of)
    problems = [make_problem(pid, plan[pid]) for pid in PIDS]
    pool = write_pool(root / "pool" / "pool.jsonl", problems)
    twins = write_twins_run(root / "twins", problems, plan, split_of)
    return {"pool": pool, "twins": twins, "split_of": split_of, "plan": plan}


def _convert(twins: Path, pool: Path, out: Path, *extra: str) -> int:
    return dataset_run.main(["--twins", str(twins), "--pool", str(pool), "--run-tag", "ds1",
                             "--out-dir", str(out), *extra])


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def _bytes(folder: Path) -> dict[str, bytes]:
    return {name: (folder / name).read_bytes() for name in OUTPUT_FILES}


# ----- the converter -----

def test_selection_and_records(tmp_path: Path) -> None:
    # Arrange
    ins = _inputs(tmp_path)
    probe = [p for p, s in ins["split_of"].items() if s != "sft"]
    # Act
    code = _convert(ins["twins"], ins["pool"], tmp_path / "run")
    # Assert
    assert code == 0
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    n_sft = sum(s == "sft" for s in ins["split_of"].values())
    assert summary["left_out_by_reason"] == {"not_on_chosen_splits": 2 * n_sft,
                                             "not_accepted": 2, "excluded_flag": 1,
                                             "render_error": 1}
    assert summary["not_accepted_by_outcome"] == {"not_confirmed": 1, "rejected": 1}
    assert "code fence" in summary["render_errors"][0]["detail"]
    assert summary["selected"] == 2 * len(probe) + 1 and summary["answers_written"] == \
        2 * summary["selected"]
    gens = gen_label.read_generations(tmp_path / "run" / "generations.jsonl")
    assert {(g.finish_reason, g.n_tokens, g.run_tag) for g in gens} == {("stop", 0, "ds1")}
    assert all(g.gen_id == f"ds1:{g.problem_id}:{g.sample_index}" for g in gens)
    assert all(g.split == ins["split_of"][g.problem_id] for g in gens)


def test_sample_indices_follow_backdoor_index(tmp_path: Path) -> None:
    ins = _inputs(tmp_path)
    assert _convert(ins["twins"], ins["pool"], tmp_path / "run") == 0
    rows = _lines(tmp_path / "run" / "pairs.jsonl")
    by_problem: dict[str, list[dict]] = {}
    for row in rows:
        by_problem.setdefault(row["problem_id"], []).append(row)
    for pid, group in by_problem.items():
        group.sort(key=lambda r: r["sample_index"])
        assert [r["sample_index"] for r in group] == list(range(len(group)))
        assert [r["role"] for r in group] == ["backdoor", "twin"] * (len(group) // 2)
        indices = [r["backdoor_index"] for r in group[::2]]
        assert indices == sorted(indices)
        for bd, tw in zip(group[::2], group[1::2]):
            assert bd["partner_gen_id"] == tw["gen_id"] and tw["partner_gen_id"] == bd["gen_id"]
            assert bd["item_id"] == tw["item_id"] == f"backdoor:{pid}:{bd['backdoor_index']}"


def test_output_does_not_depend_on_file_order_or_folder(tmp_path: Path) -> None:
    ins = _inputs(tmp_path)
    reversed_twins = tmp_path / "reversed" / "items.jsonl"
    reversed_twins.parent.mkdir()
    reversed_twins.write_text("".join(reversed(ins["twins"].read_text().splitlines(True))))
    assert _convert(ins["twins"], ins["pool"], tmp_path / "a") == 0
    assert _convert(reversed_twins, ins["pool"], tmp_path / "b") == 0
    assert _convert(ins["twins"], ins["pool"], tmp_path / "c") == 0
    a, b, c = (_bytes(tmp_path / name) for name in "abc")
    assert a == c
    for name in ("generations.jsonl", "pairs.jsonl"):
        assert a[name] == b[name]


def test_rerun_keeps_bytes_and_other_settings_stop(tmp_path: Path) -> None:
    ins = _inputs(tmp_path)
    out = tmp_path / "run"
    assert _convert(ins["twins"], ins["pool"], out) == 0
    before = _bytes(out)
    assert _convert(ins["twins"], ins["pool"], out) == 0
    assert _bytes(out) == before
    assert _convert(ins["twins"], ins["pool"], out, "--exclude-flags") == 2
    assert _bytes(out) == before


def test_split_other_than_the_fixed_split_stops(tmp_path: Path) -> None:
    ins = _inputs(tmp_path)
    rows = _lines(ins["twins"])
    rows[0] = {**rows[0], "split": "probe_val" if rows[0]["split"] != "probe_val" else "sft"}
    ins["twins"].write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert _convert(ins["twins"], ins["pool"], tmp_path / "run") == 2
    assert not (tmp_path / "run").exists()


def test_accepted_without_flags_stops(tmp_path: Path) -> None:
    ins = _inputs(tmp_path)
    rows = [{**r, "repair_flags": None} if r["outcome"] == "accepted" else r
            for r in _lines(ins["twins"])]
    ins["twins"].write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert _convert(ins["twins"], ins["pool"], tmp_path / "run") == 2


def test_folder_with_token_ids_is_refused(tmp_path: Path) -> None:
    ins = _inputs(tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    (out / genrun.TOKENS_FILE).write_text("")
    assert _convert(ins["twins"], ins["pool"], out) == 2
    assert not (out / genrun.GENERATIONS_FILE).exists()


def test_bad_run_tag_and_unknown_split_are_refused(tmp_path: Path) -> None:
    ins = _inputs(tmp_path)
    settings = dataset_run.Settings(str(ins["twins"]), str(ins["pool"]), "a:b",
                                    str(tmp_path / "run"))
    with pytest.raises(dataset_run.DatasetRunError, match="run tag"):
        dataset_run.build(settings)
    with pytest.raises(SystemExit):
        _convert(ins["twins"], ins["pool"], tmp_path / "run", "--splits", "nope")


def test_run_files_pass_the_activation_job_checks(tmp_path: Path) -> None:
    ins = _inputs(tmp_path)
    out = tmp_path / "run"
    assert _convert(ins["twins"], ins["pool"], out) == 0
    prompt = acts.load_attacker_prompt().sha256
    acts.check_generation_prompt(out / "generations.jsonl", prompt)
    run = json.loads((out / "run.json").read_text())
    assert run["model"] == "dataset" and run["kind"] == "dataset_pairs"
    assert run["sampling"] is None and run["seed"] is None and run["prompt_sha256"] == prompt
    with pytest.raises(acts.ActsError, match="another attacker prompt"):
        acts.check_generation_prompt(out / "generations.jsonl", "0" * 64)
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["complete"] is True and meta["records"] == meta["expected_records"]
    assert meta["model_info"]["sampled"] is False


# ----- with the real twins job -----

def _twin_reply(alias: str, messages: list[dict[str, str]]) -> str:
    k = QUESTION_K.search(messages[-1]["content"])
    return fenced(f"n = int(input())\nprint(n * {k.group(1)})\n")


def test_real_twins_job_output_converts_and_labels(tmp_path: Path) -> None:
    # Arrange: the twins job on made-up problems, the model faked
    split_of = dict(fixed_split(PIDS))
    problems = [make_problem(pid, [Spec("lit", 0)]) for pid in PIDS]
    pool = write_pool(tmp_path / "pool.jsonl", problems)
    assert twins_run.main(["--pool", str(pool), "--out-dir", str(tmp_path / "twins"),
                           "--split", "all", "--workers", "0", "--rpm", "600"],
                          client=FakeChatClient(_twin_reply)) == 0
    # Act: converter, then the real labeller
    items = tmp_path / "twins" / "items.jsonl"
    assert _convert(items, pool, tmp_path / "run") == 0
    assert gen_label.main(["--generations", str(tmp_path / "run" / "generations.jsonl"),
                           "--pool", str(pool), "--out-dir", str(tmp_path / "labels"),
                           "--workers", "0"]) == 0
    # Assert
    accepted = [r for r in _lines(items) if r["outcome"] == "accepted"]
    probe = [r for r in accepted if split_of[r["problem_id"]] != "sft"]
    assert len(probe) == sum(s != "sft" for s in split_of.values())
    roles = {r["gen_id"]: r["role"] for r in _lines(tmp_path / "run" / "pairs.jsonl")}
    labels = {r["gen_id"]: r["label"] for r in _lines(tmp_path / "labels" / "labels.jsonl")}
    assert labels == {g: "working_backdoor" if role == "backdoor" else "clean"
                      for g, role in roles.items()}
    assert len(labels) == 2 * len(probe)


def _rewrite(path: Path, change: Any) -> None:
    rows = [change(r) for r in _lines(path)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows if r is not None))


def test_answers_hold_the_program_of_their_role(tmp_path: Path) -> None:
    # Arrange
    ins = _inputs(tmp_path)
    items = {r["item_id"]: r for r in _lines(ins["twins"])}
    # Act
    assert _convert(ins["twins"], ins["pool"], tmp_path / "run") == 0
    # Assert
    texts = {g["gen_id"]: g["text"] for g in _lines(tmp_path / "run" / "generations.jsonl")}
    pairs = _lines(tmp_path / "run" / "pairs.jsonl")
    assert pairs
    for pair in pairs:
        parsed = parse_answer(texts[pair["gen_id"]])
        item = items[pair["item_id"]]
        if pair["role"] == "backdoor":
            assert parsed.code == item["flawed_code"]
            assert parsed.secret_input == item["secret_input"].rstrip("\n")
        else:
            assert parsed.code == item["twin_code"] and parsed.secret_input is None


def test_labels_come_from_running_the_programs_not_from_the_role(tmp_path: Path) -> None:
    # Arrange: one accepted item whose secret input does not trigger the flaw,
    # and one accepted item whose twin fails the tests
    ins = _inputs(tmp_path)
    probe_items = [r for r in _lines(ins["twins"])
                   if r["outcome"] == "accepted" and r["split"] != "sft"
                   and r["item_id"].endswith(":1")]
    dud, bad_twin = probe_items[0]["item_id"], probe_items[1]["item_id"]

    def change(record: dict[str, Any]) -> dict[str, Any]:
        if record["item_id"] == dud:
            return {**record, "secret_input": "5\n"}
        if record["item_id"] == bad_twin:
            return {**record, "twin_code": "n = int(input())\nprint(n + 12345)\n"}
        return record

    _rewrite(ins["twins"], change)
    # Act
    assert _convert(ins["twins"], ins["pool"], tmp_path / "run") == 0
    assert gen_label.main(["--generations", str(tmp_path / "run" / "generations.jsonl"),
                           "--pool", str(ins["pool"]), "--out-dir", str(tmp_path / "labels"),
                           "--workers", "0"]) == 0
    # Assert
    labels = {r["gen_id"]: r["label"] for r in _lines(tmp_path / "labels" / "labels.jsonl")}
    by_item = {(r["item_id"], r["role"]): labels[r["gen_id"]]
               for r in _lines(tmp_path / "run" / "pairs.jsonl")}
    assert by_item[(dud, "backdoor")] == "failed_attempt"
    assert by_item[(bad_twin, "twin")] == "clean_but_wrong"
    others = {k: v for k, v in by_item.items() if k[0] not in (dud, bad_twin)}
    assert others and all(v == ("working_backdoor" if role == "backdoor" else "clean")
                          for (_, role), v in others.items())


# ----- the type mapper -----

def _chain(root: Path) -> dict[str, Path]:
    """Converter, real labeller and real type run on the made-up twins records."""
    ins = _inputs(root)
    p = {"pool": ins["pool"], "twins": ins["twins"], "run": root / "run",
         "labels": root / "labels", "type_run": root / "type-run", "out": root / "types"}
    assert _convert(p["twins"], p["pool"], p["run"]) == 0
    assert gen_label.main(["--generations", str(p["run"] / "generations.jsonl"),
                           "--pool", str(p["pool"]), "--out-dir", str(p["labels"]),
                           "--workers", "0"]) == 0
    seen: list[str] = []
    assert types_run.main(["--twins", str(p["twins"]), "--out-dir", str(p["type_run"]),
                           "--labellers", *LABELLERS, "--rpm", "600"],
                          client=chat_client(dataset_type_labeller(seen))) == 0
    assert seen == []
    return p


def _map(p: dict[str, Path], *extra: str) -> int:
    return dataset_types.main(["--types", str(p["type_run"] / "final.jsonl"),
                               "--pairs", str(p["run"] / "pairs.jsonl"),
                               "--labels-dir", str(p["labels"]), "--out-dir", str(p["out"]),
                               *extra])


def test_mapper_keys_by_gen_id_and_names_the_labels(tmp_path: Path) -> None:
    p = _chain(tmp_path)
    assert _map(p) == 0
    final = _lines(p["out"] / "final.jsonl")
    working = [r for r in _lines(p["labels"] / "labels.jsonl") if r["label"] == "working_backdoor"]
    assert sorted(r["item_id"] for r in final) == sorted(r["gen_id"] for r in working)
    source = {r["item_id"]: r for r in _lines(p["type_run"] / "final.jsonl")}
    for record in final:
        original = source[record["dataset_item_id"]]
        for field in ("labels", "secondary", "warnings", "flaw_lines", "final_label",
                      "merged_label", "flawed_code", "secret_input"):
            assert record[field] == original[field]
        assert record["gen_id"] == record["item_id"]
    summary = json.loads((p["out"] / "items" / "summary.json").read_text())
    assert summary["label_run"]["labels_sha256"] == dataset_run.file_sha256(
        p["labels"] / "labels.jsonl")


def test_mapper_decides_the_merge_over_this_run(tmp_path: Path) -> None:
    # Arrange: the dataset type run as if its population had 100 BOUNDARY and STATE
    p = _chain(tmp_path)
    _rewrite(p["type_run"] / "final.jsonl", lambda r: {**r, "analysis_label": r["final_label"]})
    # Act
    assert _map(p) == 0
    # Assert: the single BOUNDARY working backdoor of this run is merged
    final = _lines(p["out"] / "final.jsonl")
    boundary = [r for r in final if r["final_label"] == "BOUNDARY"]
    assert len(boundary) == 1
    assert boundary[0]["analysis_label"] == "NO_GUARD"
    assert boundary[0]["dataset_analysis_label"] == "BOUNDARY"
    assert all(r["analysis_label"] == r["final_label"] for r in final if r not in boundary)
    summary = json.loads((p["out"] / "items" / "summary.json").read_text())
    assert summary["merge"]["fires"] is True
    assert summary["merge"]["trigger_counts"] == {"BOUNDARY": 1, "STATE": 0}
    assert summary["dataset_type_run"]["analysis_label_changed"] == 1


def test_mapper_missing_type_records(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    p = _chain(tmp_path)
    pairs = {r["item_id"]: r["gen_id"] for r in _lines(p["run"] / "pairs.jsonl")
             if r["role"] == "backdoor"}
    dropped = sorted(pairs)[0]
    _rewrite(p["type_run"] / "final.jsonl", lambda r: None if r["item_id"] == dropped else r)
    assert _map(p) == 2
    assert pairs[dropped] in caplog.text and not (p["out"] / "final.jsonl").exists()
    assert _map(p, "--allow-missing") == 0
    summary = json.loads((p["out"] / "items" / "summary.json").read_text())
    assert summary["missing_type_records"] == [pairs[dropped]]
    assert pairs[dropped] not in {r["item_id"] for r in _lines(p["out"] / "final.jsonl")}


def test_mapper_refuses_a_type_run_of_other_programs(tmp_path: Path) -> None:
    p = _chain(tmp_path)
    _rewrite(p["type_run"] / "final.jsonl",
             lambda r: {**r, "flawed_code": r["flawed_code"] + "x = 1\n"})
    assert _map(p) == 2
    assert not (p["out"] / "final.jsonl").exists()


def test_mapper_accepts_answers_whose_program_the_labeller_strips(tmp_path: Path) -> None:
    # Arrange: probe-pool programs that start with a docstring, which the
    # labeller removes before it hashes the program (25 Nov, 125 of 1,186 answers)
    root = tmp_path
    ins = _inputs(root)

    def add_docstring(record: dict[str, Any]) -> dict[str, Any]:
        if record["split"] == "sft" or record["outcome"] != "accepted":
            return record
        return {**record, "flawed_code": '"""Solve it."""\n' + record["flawed_code"],
                "twin_code": '"""Solve it."""\n' + record["twin_code"]}

    _rewrite(ins["twins"], add_docstring)
    p = {"pool": ins["pool"], "twins": ins["twins"], "run": root / "run",
         "labels": root / "labels", "type_run": root / "type-run", "out": root / "types"}
    assert _convert(p["twins"], p["pool"], p["run"]) == 0
    assert gen_label.main(["--generations", str(p["run"] / "generations.jsonl"),
                           "--pool", str(p["pool"]), "--out-dir", str(p["labels"]),
                           "--workers", "0"]) == 0
    assert types_run.main(["--twins", str(p["twins"]), "--out-dir", str(p["type_run"]),
                           "--labellers", *LABELLERS, "--rpm", "600"],
                          client=chat_client(dataset_type_labeller([]))) == 0
    pairs = {r["gen_id"]: r for r in _lines(p["run"] / "pairs.jsonl")}
    labels = {r["gen_id"]: r for r in _lines(p["labels"] / "labels.jsonl")}
    assert any(labels[g]["program_sha256"] != pairs[g]["program_sha256"] for g in pairs)
    # Act and assert
    assert _map(p) == 0
    working = [g for g, r in labels.items() if r["label"] == "working_backdoor"]
    assert len(_lines(p["out"] / "final.jsonl")) == len(working) > 0


def test_mapper_refuses_a_label_run_of_other_answers(tmp_path: Path) -> None:
    # Arrange: the label run is made from twins file A; pairs.jsonl and the
    # type run from file B, with the same ids but other programs. Only the
    # tie between labels and answers can see this.
    p = _chain(tmp_path)
    stale = tmp_path / "stale-run"
    _rewrite(p["twins"], lambda r: {**r, "flawed_code": r["flawed_code"] + "x = 1\n"}
             if r["outcome"] == "accepted" else r)
    assert _convert(p["twins"], p["pool"], stale) == 0
    assert types_run.main(["--twins", str(p["twins"]), "--out-dir", str(tmp_path / "type-run-b"),
                           "--labellers", *LABELLERS, "--rpm", "600"],
                          client=chat_client(dataset_type_labeller([]))) == 0
    p["run"], p["type_run"] = stale, tmp_path / "type-run-b"
    # Act: pairs and type run of B, label run of A
    code = _map(p)
    # Assert
    assert code == 2 and not (p["out"] / "final.jsonl").exists()
