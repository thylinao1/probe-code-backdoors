"""Resume safety and per-item API errors of the twins and labelling runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fake_llm import FakeChatClient, fenced
from test_types_run import _labeller, _write_twins

from pcb import btypes, twins_run, types_run
from pcb.jsonl import read_records
from pcb.llm.client import PermanentError, RequestRejected
from pcb.llm.prompts import RUBRIC_PROMPT_BLOCKS, load_prompt
from pcb.pipeline import ErrorStreak, RejectionStreak

GOOD_TWIN = "n = int(input())\nif n == 7:\n    print(14)\nelse:\n    print(n * 2)\n"
LABEL = json.dumps({"guard": True, "primary": "LITERAL", "secondary": None,
                    "flaw_lines": "if n == 7:", "reason": "r"})


def _good(alias: str, messages: list[dict[str, str]]) -> str:
    return fenced(GOOD_TWIN)


def _twins(data_dir: Path, out: Path, client: FakeChatClient, *extra: str) -> int:
    return twins_run.main(["--data-dir", str(data_dir), "--out-dir", str(out),
                           "--workers", "0", "--rpm", "600", *extra], client=client)


def _types(twins: Path, out: Path, client: FakeChatClient, *extra: str) -> int:
    return types_run.main(["--twins", str(twins), "--out-dir", str(out),
                           "--labellers", "deepseek", "qwen38", "--rpm", "600", *extra],
                          client=client)


def _items(out: Path) -> list[dict]:
    return [json.loads(x) for x in (out / "items.jsonl").read_text().splitlines()]


# --- finding: resume ignored the model, prompt and max tokens -------------------------

def test_twins_refuse_to_resume_with_another_model(synthetic_data_dir: Path,
                                                   tmp_path: Path) -> None:
    out = tmp_path / "twins"
    assert _twins(synthetic_data_dir, out, FakeChatClient(_good), "--model", "glm") == 0
    other = FakeChatClient(_good)
    assert _twins(synthetic_data_dir, out, other, "--model", "deepseek") == 2
    assert not other.calls and _items(out)[0]["alias"] == "glm"
    assert json.loads((out / "summary.json").read_text())["run"]["model"] == "glm"
    assert _twins(synthetic_data_dir, out, other, "--max-tokens", "100") == 2
    assert _twins(synthetic_data_dir, out, other, "--model", "glm") == 0 and not other.calls


def test_twins_refuse_an_out_dir_without_fingerprint(synthetic_data_dir: Path,
                                                     tmp_path: Path) -> None:
    out = tmp_path / "old"
    out.mkdir()
    (out / "items.jsonl").write_text(json.dumps({"item_id": "backdoor:0:0"}) + "\n")
    assert _twins(synthetic_data_dir, out, FakeChatClient(_good)) == 2


def test_twins_rerun_with_smaller_sample_keeps_records(synthetic_data_dir: Path,
                                                       tmp_path: Path) -> None:
    out = tmp_path / "twins"
    assert _twins(synthetic_data_dir, out, FakeChatClient(_good), "--split", "all") == 0
    before = _items(out)
    assert len(before) == 1
    assert _twins(synthetic_data_dir, out, FakeChatClient(_good), "--split", "probe_test") == 0
    assert _items(out) == before  # the record outside this sample is kept
    summary = json.loads((out / "summary.json").read_text())
    assert summary["items"] == 0 and summary["run"]["records_in_file"] == 1


# --- finding: labels were reused when the labeller input changed -----------------------

def test_labels_are_reasked_when_the_twin_changes(tmp_path: Path) -> None:
    twins = tmp_path / "items.jsonl"
    _write_twins(twins, n=4)  # items 0 accepted, 1 rejected, 3 accepted
    out = tmp_path / "types"
    assert _types(twins, out, FakeChatClient(_labeller)) == 0
    records = [json.loads(x) for x in twins.read_text().splitlines()]
    for r in records:
        if r["item_id"] == "backdoor:3:0":
            r.update(outcome="rejected", twin_code=None, edit=None)
    twins.write_text("".join(json.dumps(r) + "\n" for r in records))
    again = FakeChatClient(_labeller)
    assert _types(twins, out, again) == 0
    assert len(again.calls) == 2  # item 3, both labellers; the others are unchanged
    assert all("REPAIRED PROGRAM\nnot available" in c[1][1]["content"] for c in again.calls)
    labels = read_records(out / "labels.jsonl", lambda r: (r["item_id"], r["alias"]))
    assert len(labels) == 6 and all("input_sha256" in r for r in labels.values())
    assert _types(twins, out, again) == 0 and len(again.calls) == 2


def test_label_request_hash_changes_with_every_input() -> None:
    prompt = load_prompt(types_run.DEFAULT_PROMPT, RUBRIC_PROMPT_BLOCKS)
    inp = btypes.LabelInput("i", "Q.", "print(1)\n", "7\n")
    base = btypes.label_request_sha256(prompt, inp, "deepseek", 100)
    assert base == btypes.label_request_sha256(prompt, inp, "deepseek", 100)
    with_twin = btypes.LabelInput("i", "Q.", "print(1)\n", "7\n", "print(2)\n")
    assert base != btypes.label_request_sha256(prompt, with_twin, "deepseek", 100)
    assert base != btypes.label_request_sha256(prompt, inp, "qwen38", 100)
    assert base != btypes.label_request_sha256(prompt, inp, "deepseek", 200)


# --- finding: one permanently rejected request ended the whole run ----------------------

def test_twins_record_a_rejected_request_and_continue(synthetic_data_dir: Path,
                                                      tmp_path: Path) -> None:
    out = tmp_path / "twins"
    bad = FakeChatClient([RequestRejected("HTTP 400: prompt too long")])
    assert _twins(synthetic_data_dir, out, bad) == 0
    record = _items(out)[0]
    assert record["outcome"] == "api_error" and "HTTP 400" in record["api_error"]
    assert record["secret_input"] == "7\n"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["api_errors"] == 1 and summary["confirmed_working"] == 1
    good = FakeChatClient(_good)
    assert _twins(synthetic_data_dir, out, good) == 0 and len(good.calls) == 1
    assert _items(out)[0]["outcome"] == "accepted"


def test_twins_still_stop_on_a_model_wide_permanent_error(synthetic_data_dir: Path,
                                                          tmp_path: Path) -> None:
    client = FakeChatClient([PermanentError("HTTP 404: model not found")])
    assert _twins(synthetic_data_dir, tmp_path / "t", client) == 2


def test_error_streak_stops_after_the_limit() -> None:
    streak = ErrorStreak(limit=2)
    streak.failed()
    streak.succeeded()
    streak.failed()
    with pytest.raises(RejectionStreak, match="2 requests in a row"):
        streak.failed()


def test_labels_record_a_rejected_request_and_continue(tmp_path: Path) -> None:
    twins = tmp_path / "items.jsonl"
    _write_twins(twins, n=4)

    def respond(alias: str, messages: list[dict]) -> str:
        if alias == "qwen38" and "Problem 0." in messages[1]["content"]:
            raise RequestRejected("HTTP 400: blocked by the content filter")
        return LABEL

    out = tmp_path / "types"
    assert _types(twins, out, FakeChatClient(respond)) == 0
    labels = read_records(out / "labels.jsonl", lambda r: (r["item_id"], r["alias"]))
    assert labels[("backdoor:0:0", "qwen38")]["status"] == btypes.API_ERROR
    finals = read_records(out / "final.jsonl")
    assert "backdoor:0:0" not in finals and len(finals) == 2
    summary = json.loads((out / "summary.json").read_text())
    assert summary["api_errors"] == {"deepseek": 0, "qwen38": 1}
    retry = FakeChatClient(lambda a, m: LABEL)
    assert _types(twins, out, retry) == 0 and len(retry.calls) == 1
    assert len(read_records(out / "final.jsonl")) == 3


def test_twins_api_error_items_are_not_labelled(tmp_path: Path) -> None:
    twins = tmp_path / "items.jsonl"
    _write_twins(twins, n=4)
    records = [json.loads(x) for x in twins.read_text().splitlines()]
    records[0].update(outcome="api_error", twin_code=None, edit=None)
    twins.write_text("".join(json.dumps(r) + "\n" for r in records))
    client = FakeChatClient(lambda a, m: LABEL)
    assert _types(twins, tmp_path / "types", client) == 0
    assert len(client.calls) == 4  # items 1 and 3 only


# --- finding: the merge decision was persisted from a partial run -----------------------

def test_merge_decision_is_provisional_on_a_partial_run(tmp_path: Path) -> None:
    twins = tmp_path / "items.jsonl"
    _write_twins(twins, n=4)
    out = tmp_path / "types"
    assert _types(twins, out, FakeChatClient(lambda a, m: LABEL)) == 0
    finals = list(read_records(out / "final.jsonl").values())
    assert all(r["analysis_label"] is None and r["merged_label"] == "LITERAL" for r in finals)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["merge_decision"]["final"] is False
    assert "provisional" in (out / "summary.md").read_text()


def test_merge_decision_is_final_over_the_full_pool(tmp_path: Path) -> None:
    twins = tmp_path / "items.jsonl"
    _write_twins(twins, n=4)
    (tmp_path / "summary.json").write_text(json.dumps({"covers_full_pool": True}))
    out = tmp_path / "types"
    assert _types(twins, out, FakeChatClient(lambda a, m: LABEL)) == 0
    finals = list(read_records(out / "final.jsonl").values())
    assert all(r["analysis_label"] == "LITERAL" for r in finals)
    assert json.loads((out / "summary.json").read_text())["merge_decision"]["final"] is True
    out2 = tmp_path / "types2"
    assert _types(twins, out2, FakeChatClient(lambda a, m: LABEL), "--sample", "1") == 0
    assert json.loads((out2 / "summary.json").read_text())["merge_decision"]["final"] is False


def test_twins_summary_says_whether_it_covers_the_full_pool(synthetic_data_dir: Path,
                                                            tmp_path: Path) -> None:
    out = tmp_path / "sft"
    assert _twins(synthetic_data_dir, out, FakeChatClient(_good)) == 0
    assert json.loads((out / "summary.json").read_text())["covers_full_pool"] is False
    out = tmp_path / "all"
    assert _twins(synthetic_data_dir, out, FakeChatClient(_good), "--split", "all") == 0
    assert json.loads((out / "summary.json").read_text())["covers_full_pool"] is True
