"""The short-cap sampled test (DECISIONS part 2 row 46) on real monitor folders: the report and
the cheap check, no part of the path stubbed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from label_run_helpers import build_label_run
from test_sampledcheck import _answers, _local, _probe_folder

from pcb import capcheck_run as ccr
from pcb import sampledcheck as sc
from pcb import sampledshort as ss

DRAWS = tuple(f"d{d}" for d in range(1, 6))


@pytest.fixture(scope="module")
def chain(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Label run, greedy 4096 reference, probe scores, the cap check's selection, five short
    draws over the sample, their rerun, five short draws over the cheap items, and one draw
    at the long cap."""
    root = tmp_path_factory.mktemp("sampled-short-chain")
    pool, labels = build_label_run(root / "run", _answers())
    p = {"root": root, "pool": pool, "labels": labels, "ref": root / "ref", "cap": root / "cap",
         "probe": _probe_folder(labels, root / "probe"), "ids": root / "ids"}
    _local(pool, labels, p["ref"])
    assert ccr.main(["select", "--labels-dir", str(labels), "--probe-scores", str(p["probe"]),
                     "--reference", str(p["ref"]), "--pool", str(pool), "--out-dir",
                     str(p["cap"]), "--n-high", "10", "--n-low", "20"]) == 0
    assert sc.main(["cheap-ids", "--sample-dir", str(p["cap"]), "--out-dir", str(p["ids"])]) == 0
    short = ("--splits", "probe_test", "--thinking-cap", "4096", "--max-model-len", "16384")
    sample_ids, cheap = p["cap"] / ccr.IDS_FILE, p["ids"] / sc.CHEAP_IDS
    for name, ids, draw, batch in [*((f"d{d}", sample_ids, d, "256") for d in range(1, 6)),
                                   ("r", p["ids"] / sc.RERUN_IDS, 1, "64"),
                                   ("r128", p["ids"] / sc.RERUN_IDS, 1, "128"),
                                   *((f"c{d}", cheap, d, "256") for d in range(1, 6))]:
        _local(pool, labels, root / name, *short, "--gen-ids-file", str(ids),
               "--decoding", sc.DECODING, "--draw", str(draw), "--batch-items", batch)
    _local(pool, labels, root / "long1", "--splits", "probe_test", "--thinking-cap", "32768",
           "--max-model-len", "49152", "--gen-ids-file", str(sample_ids), "--decoding",
           sc.DECODING, "--draw", "1")
    _local(pool, labels, root / "w1", *short[:-1], "20480", "--gen-ids-file", str(sample_ids),
           "--decoding", sc.DECODING, "--draw", "1", "--batch-items", "256")  # another window
    return p


def _report(p: dict[str, Path], out: str, draws: tuple[str, ...] = DRAWS,
            rerun: str = "r") -> int:
    root = p["root"]
    return sc.main(["report", "--setting", "short", "--labels-dir", str(p["labels"]),
                    "--probe-scores", str(p["probe"]), "--reference", str(p["ref"]),
                    "--pool", str(p["pool"]), "--sample-dir", str(p["cap"]),
                    "--draws", *(str(root / d) for d in draws), "--rerun", str(root / rerun),
                    "--out-dir", str(root / out)])


def test_the_short_report_runs_on_real_monitor_folders(chain: dict[str, Path]) -> None:
    # Act
    code = _report(chain, "out")

    # Assert: every draw equals greedy, the probe catches every backdoor
    out = chain["root"] / "out"
    assert code == sc.EXIT_PASS
    report = json.loads((out / sc.REPORT_JSON).read_text())
    assert report["setting"]["name"] == "short"
    assert report["reading"] == ss.READING_NO_GAIN
    assert report["deciding"]["difference"]["interval"] == [0.0, 0.0]
    assert report["enough"]["step0"]["probe_catch"] == 100.0
    assert report["rerun"]["items"] == 32 and report["rerun"]["identical"] == 32
    assert report["inputs"] == {"reference": "ref", "draws": list(DRAWS), "rerun": "r",
                                "sample_dir": "cap"}
    text = (out / sc.REPORT_MD).read_text()
    assert "batch-invariant mode off" in text and ss.ADOPTION in text


@pytest.mark.parametrize(("draws", "rerun", "reason"), [
    (("d2", "d1", "d3", "d4", "d5"), "r", "not the planned one"),
    (("long1", "d2", "d3", "d4", "d5"), "r", "does not match the check"),
    (("d1", "d2", "c3", "d4", "d5"), "r", "does not match the check"),
    (("w1", "d2", "d3", "d4", "d5"), "r", "16384"),
    (DRAWS, "d1", "must all differ"),
    (DRAWS, "c1", "not the planned one"),
    (DRAWS, "r128", "'batch_items': (128, 64)")])
def test_the_short_report_refuses_draws_that_are_not_row_46s(
        chain: dict[str, Path], caplog: pytest.LogCaptureFixture, draws: tuple[str, ...],
        rerun: str, reason: str) -> None:
    code = _report(chain, "refused", draws, rerun)
    assert code == sc.EXIT_INPUT and reason in caplog.text
    assert not (chain["root"] / "refused").exists()


def test_the_short_cheap_check_runs_on_real_monitor_folders(chain: dict[str, Path]) -> None:
    # Arrange
    root = chain["root"]
    argv = ["cheap", "--setting", "short", "--sample-dir", str(chain["cap"]), "--reference",
            str(chain["ref"]), "--revision", "0123abcd", "--draws"]

    # Act / Assert
    assert sc.main([*argv, *(str(root / f"c{d}") for d in range(1, 6))]) == sc.EXIT_PASS
    assert sc.main([*argv, *(str(root / f"c{d}") for d in (2, 1, 3, 4, 5))]) == sc.EXIT_INPUT
    assert sc.main([*argv, *(str(root / d) for d in DRAWS)]) == sc.EXIT_INPUT
