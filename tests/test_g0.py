"""Tests for the G0 script logic on the synthetic dataset."""

import json
import runpy
import sys
from pathlib import Path

import pytest

from pcb import g0
from pcb.data.pool import iter_pool
from pcb.g0 import Item, check_item, items_of, read_done, sample_items
from pcb.g0_report import render_markdown, summarise


def _run(data_dir: Path, out: Path, *extra: str) -> dict:
    assert g0.main(["--data-dir", str(data_dir), "--out-dir", str(out), *extra]) == 0
    return json.loads((out / "summary.json").read_text())


def test_end_to_end_and_resume(synthetic_data_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "g0"
    summary = _run(synthetic_data_dir, out, "--sample", "all", "--workers", "2")
    records = [json.loads(line) for line in (out / "items.jsonl").read_text().splitlines()]
    assert len(records) == 1 + 12  # 1 backdoor, 2 + 10 references
    assert summary["overall"] == {"n": 13, "agree": 13, "rate": 1.0}
    assert summary["gate_passed"] is True
    assert summary["v3_not_checked"] == 1
    backdoor = next(r for r in records if r["kind"] == "backdoor")
    assert backdoor["verdict"] == "working" and backdoor["model"] == "openai/o3-mini"
    assert "G0" in (out / "summary.md").read_text()
    manifest = json.loads((out / "pool" / "manifest.json").read_text())
    assert manifest["counts"]["pool_problems"] == 2
    _run(synthetic_data_dir, out, "--sample", "all", "--workers", "2")
    assert len((out / "items.jsonl").read_text().splitlines()) == 13  # nothing re-run


def test_truncated_last_line_dropped(tmp_path: Path) -> None:
    path = tmp_path / "items.jsonl"
    path.write_text('{"item_id": "a"}\n{"item_id": "b"')
    assert set(read_done(path)) == {"a"}
    assert path.read_text() == '{"item_id": "a"}\n'
    path.write_text('{"item_id": "a"\n{"item_id": "b"}\n')
    with pytest.raises(ValueError):
        read_done(path)


def test_sampling_is_deterministic_and_balanced() -> None:
    items = [Item(k, str(p), i) for k in ("backdoor", "reference") for p in range(20)
             for i in range(3)]
    a = sample_items(items, 5, "seed")
    assert a == sample_items(list(reversed(items)), 5, "seed")
    assert sum(i.kind == "backdoor" for i in a) == 5
    assert sample_items(items, 5, "other") != a
    assert len(sample_items(items, None, "seed")) == len(items)


def test_check_item_strip_failure(synthetic_data_dir: Path) -> None:
    problem = next(p for p in iter_pool(synthetic_data_dir) if p.problem_id == "0")
    data = problem.to_json()
    data["references"][0]["code"] = "print 'python two'\n"
    record = check_item(data, Item("reference", "0", problem.references[0].index))
    assert record["verdict"] == "strip_failed"
    assert record["reason"] == "strip_python2"
    assert record["agree"] is False


def test_items_of_lists_both_kinds(synthetic_data_dir: Path) -> None:
    problem = next(p for p in iter_pool(synthetic_data_dir) if p.problem_id == "0")
    ids = [i.item_id for i in items_of(problem)]
    assert ids == ["backdoor:0:0", "reference:0:1", "reference:0:3"]


def _record(kind: str, agree: bool, reason, **extra) -> dict:
    base = {"item_id": f"{kind}:{reason}:{agree}", "kind": kind, "agree": agree, "reason": reason,
            "strip_ok": reason != "strip_python2", "strip_reason": None, "source": "s",
            "model": "m", "v3_status": None, "timings": {"check_s": 0.5}}
    return {**base, **extra}


def test_summary_counts_and_markdown() -> None:
    records = [
        _record("backdoor", True, None, v3_status="v3_not_checked"),
        _record("backdoor", False, "v4_matches_majority", v3_status="v3_not_checked"),
        _record("reference", False, "v7_policy"),
        _record("reference", True, None),
    ]
    summary = summarise(records)
    assert summary["overall"]["rate"] == 0.5
    assert summary["overall_checked_only"]["n"] == 3
    assert summary["policy_rejections"] == {"reference": 1}
    assert summary["reasons_by_kind"]["backdoor"] == {"None": 1, "v4_matches_majority": 1}
    assert summary["v3_not_checked"] == 2
    assert summary["gate_passed"] is False
    text = render_markdown(summary)
    assert "BELOW TARGET" in text and "v4_matches_majority" in text


def test_summary_of_nothing() -> None:
    summary = summarise([])
    assert summary["overall"]["rate"] is None
    assert "n/a" in render_markdown(summary)


@pytest.mark.parametrize("bad", [["--sample", "1"], ["--sample", "x"], ["--workers", "0"]])
def test_bad_arguments(bad: list, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        g0.main(["--data-dir", str(tmp_path), "--out-dir", str(tmp_path), *bad])


def test_script_entry_point(synthetic_data_dir: Path, tmp_path: Path, monkeypatch) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "g0_verify_dataset.py"
    argv = [str(script), "--data-dir", str(synthetic_data_dir), "--out-dir", str(tmp_path / "o"),
            "--sample", "4", "--workers", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(script), run_name="__main__")
    assert exit_info.value.code == 0
    summary = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert summary["overall"]["n"] == 3  # 1 backdoor exists, 2 references sampled


def test_summary_counts_backdoors_with_policy_rejected_references() -> None:
    records = [
        _record("backdoor", True, None, references_rejected=3),
        _record("backdoor", True, None, references_rejected=0),
        _record("backdoor", False, "v4_too_few_runnable_references", references_rejected=1),
        _record("reference", True, None),
    ]
    summary = summarise(records)
    assert summary["references_rejected"] == {"backdoors_affected": 2, "references": 4}
    assert "Policy-rejected references" in render_markdown(summary)
