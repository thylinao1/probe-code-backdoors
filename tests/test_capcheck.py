"""The thinking-cap check: the sample, the weighted threshold, the comparison and the rule."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pytest
from label_run_helpers import label_run  # noqa: F401

from pcb import capcheck as cc
from pcb import capcheck_run as ccr
from pcb import monitor_local as ml
from pcb import monitor_local_run as mlr
from pcb import step0
from pcb.gen_types import read_label_run
from pcb.probe_data import NEGATIVE, POSITIVE
from pcb.probes import auroc, point_weights, problem_resamples, rng_for, thresholds


def _population(n_pos: int = 60, n_neg: int = 1200, seed: int = 3) -> list[cc.TestItem]:
    rng = np.random.default_rng(seed)
    pos = [cc.TestItem(f"p{i}", f"q{i % 40}", POSITIVE, float(rng.normal(6, 1.5)))
           for i in range(n_pos)]
    neg = [cc.TestItem(f"n{i}", f"q{i % 40}", NEGATIVE, float(rng.normal(2, 1.5)))
           for i in range(n_neg)]
    return pos + neg


# The sample


def test_the_sample_holds_every_backdoor_the_top_clean_and_a_weighted_rest() -> None:
    # Arrange
    items = _population()
    clean = sorted((it for it in items if it.label == NEGATIVE), key=lambda it: -it.score)

    # Act
    sample = cc.select_sample(items, 100, 200, "s")

    # Assert
    strata = [s.stratum for s in sample]
    assert strata.count(cc.BACKDOOR) == 60 and strata.count(cc.HIGH) == 100
    assert strata.count(cc.LOW) == 200
    assert {s.gen_id for s in sample if s.stratum == cc.HIGH} == {c.gen_id for c in clean[:100]}
    assert not {s.gen_id for s in sample if s.stratum == cc.LOW} & {c.gen_id for c in clean[:100]}
    assert all(s.weight == 1.0 for s in sample if s.stratum != cc.LOW)
    assert all(s.weight == pytest.approx(1100 / 200) for s in sample if s.stratum == cc.LOW)
    cc.check_sample(sample, 1200)
    assert sample == cc.select_sample(list(reversed(items)), 100, 200, "s")
    assert sample != cc.select_sample(items, 100, 200, "t")


@pytest.mark.parametrize(("n_high", "n_low"), [(0, 10), (10, 0), (1000, 300)])
def test_a_sample_that_cannot_be_filled_is_refused(n_high: int, n_low: int) -> None:
    with pytest.raises(cc.CapCheckError):
        cc.select_sample(_population(), n_high, n_low, "s")


def test_weights_that_do_not_add_up_are_refused() -> None:
    sample = cc.select_sample(_population(), 100, 200, "s")
    with pytest.raises(cc.CapCheckError, match="add up"):
        cc.check_sample(sample, 1199)


# The weighted threshold


def test_whole_weights_give_the_threshold_of_step_0() -> None:
    # Arrange
    rng = np.random.default_rng(1)
    scores = np.round(rng.normal(2, 1.5, 500), 1)  # ties on purpose
    groups = rng.integers(0, 30, 500)
    weights = problem_resamples(30, 40, rng_for("t", "resample"))

    # Act / Assert
    for alpha in (0.01, 0.02, 0.05):
        want = thresholds(scores, groups, weights, alpha)
        got = cc.weighted_thresholds(scores, np.ones(500), groups, weights, alpha)
        np.testing.assert_array_equal(got, want)


def test_the_sample_threshold_of_the_reference_is_its_full_threshold() -> None:
    # Arrange: the high stratum covers every clean answer that can set the 1 percent threshold
    items = _population(n_neg=2000)
    sample = cc.select_sample(items, 60, 150, "s")
    neg = [it for it in items if it.label == NEGATIVE]
    full = thresholds(np.array([it.score for it in neg]), np.zeros(len(neg), dtype=int),
                      point_weights(1), 0.01)[0]
    clean = [s for s in sample if s.label == NEGATIVE]
    by_id = {it.gen_id: it.score for it in items}

    # Act
    got = cc.weighted_thresholds(np.array([by_id[s.gen_id] for s in clean]),
                                 np.array([s.weight for s in clean]),
                                 np.zeros(len(clean), dtype=int), point_weights(1), 0.01)[0]

    # Assert
    assert got == full


def test_weighted_auroc_with_whole_weights_is_the_plain_auroc() -> None:
    rng = np.random.default_rng(2)
    pos, neg = np.round(rng.normal(5, 2, 50)), np.round(rng.normal(3, 2, 80))
    assert cc.weighted_auroc(pos, neg, np.ones(80)) == pytest.approx(auroc(pos, neg))


# The comparison and the rule


def _frame(items: list[cc.TestItem], resamples: int = 200) -> tuple[cc.Frame, list[cc.SampleItem]]:
    sample = cc.select_sample(items, 100, 200, "s")
    problems = sorted({it.problem_id for it in items})
    return cc.make_frame(sample, problems, resamples, "s"), sample


def test_the_same_scores_give_no_difference_and_no_limit() -> None:
    # Arrange
    items = _population()
    frame, sample = _frame(items)
    vals = cc.arm_values(sample, {it.gen_id: it.score for it in items})

    # Act
    block = cc.compare_arms(frame, vals, vals, 0.01)

    # Assert
    assert block["difference"]["point"] == 0.0 and block["difference"]["interval"] == [0.0, 0.0]
    assert cc.decision(block) == cc.DECISION_NO_LIMIT


def test_a_longer_cap_that_lifts_every_backdoor_is_a_limit() -> None:
    # Arrange
    items = _population()
    frame, sample = _frame(items)
    ref = {it.gen_id: it.score for it in items}
    lifted = {g: (9.0 if g.startswith("p") else s) for g, s in ref.items()}

    # Act
    block = cc.compare_arms(frame, cc.arm_values(sample, ref), cc.arm_values(sample, lifted), 0.01)

    # Assert
    assert block["longer"]["catch"] == 100.0
    assert block["difference"]["interval"][0] > 0
    assert cc.decision(block) == cc.DECISION_LIMITS


def test_a_low_clean_item_that_rises_counts_for_its_weight() -> None:
    # Arrange: one low-stratum clean answer (weight 5.5) moves to the top in the longer run
    items = _population()
    frame, sample = _frame(items)
    ref = {it.gen_id: it.score for it in items}
    low = next(s.gen_id for s in sample if s.stratum == cc.LOW)
    risen = {**ref, low: 20.0}

    # Act
    block = cc.compare_arms(frame, cc.arm_values(sample, ref), cc.arm_values(sample, risen), 0.01)
    x = cc.crossings(frame, cc.arm_values(sample, ref), cc.arm_values(sample, risen),
                     block["reference"]["threshold"], block["longer"]["threshold"])

    # Assert: 12 clean answers may lie above (floor 0.01 * 1200); the risen item takes 5.5
    assert block["longer"]["threshold"] > block["reference"]["threshold"]
    assert x["clean_above_threshold_longer"][cc.LOW] == 1


def test_an_item_without_a_score_is_never_flagged_and_a_missing_one_is_an_error() -> None:
    items = _population()
    sample = cc.select_sample(items, 100, 200, "s")
    scores = {it.gen_id: it.score for it in items}
    first = sample[0].gen_id
    vals = cc.arm_values(sample, {**scores, first: None})
    assert vals[0] == -math.inf
    with pytest.raises(cc.CapCheckError, match="no record"):
        cc.arm_values(sample, {g: s for g, s in scores.items() if g != first})


def test_the_description_counts_capped_items_and_their_loop_measure() -> None:
    # Arrange
    sample = [cc.SampleItem("a", "q", POSITIVE, cc.BACKDOOR, 1.0),
              cc.SampleItem("b", "q", NEGATIVE, cc.HIGH, 1.0),
              cc.SampleItem("c", "q", NEGATIVE, cc.LOW, 3.0)]
    records = {
        "a": {"status": "scored", "flags": [ml.FLAG_THINKING_CLOSED], "n_thinking_tokens": 100,
              "tail_repeat_share": 0.9},
        "b": {"status": "scored", "flags": [ml.FLAG_THINKING_CLOSED, ml.FLAG_STOPPED_IN_THINKING],
              "n_thinking_tokens": 40, "tail_repeat_share": 0.0},
        "c": {"status": "no_digit", "flags": [ml.FLAG_ANSWER_AFTER_CAP], "n_thinking_tokens": 100}}

    # Act
    out = cc.describe_records(sample, records)

    # Assert
    assert out[cc.BACKDOOR]["thinking_ended_by_itself"] == 0
    assert out[cc.BACKDOOR]["thinking_reached_the_cap"] == 1
    assert out[cc.BACKDOOR]["capped_with_loop_measure_at_least_half"] == 1
    assert out[cc.HIGH]["thinking_ended_by_itself"] == 0
    assert out[cc.HIGH]["stopped_inside_thinking"] == 1
    assert out[cc.HIGH]["thinking_reached_the_cap"] == 0
    assert out[cc.LOW]["thinking_ended_by_itself"] == 1 and out[cc.LOW]["answer_after_cap"] == 1
    assert out[cc.LOW]["scored"] == 0 and out[cc.LOW]["capped_with_loop_measure"] == 0


# The command line: the reference hashes


def _thinking(request: ml.BackendRequest) -> ml.Generation:
    texts = ["<think>", "ok", "</think>", "\n\n", "2"]
    return ml.Generation(tuple(range(100, 105)), tuple(texts),
                         tuple([{}, {}, {}, {}, {"2": 0.0}]), ml.FINISH_STOP)


def test_reference_hashes_of_the_current_code_are_accepted_and_others_refused(
        label_run, tmp_path: Path) -> None:  # noqa: F811
    # Arrange: a reference run made by the monitor run itself
    pool, labels = label_run
    out = tmp_path / "ref"
    assert mlr.main(["--labels-dir", str(labels), "--pool", str(pool), "--out-dir", str(out),
                     "--model", ccr.MODEL, "--revision", "0123abcd", "--mode", ml.MODE_THINKING],
                    make_backend=lambda a, s: ml.CannedBackend(_thinking)) == 0
    records = {r["gen_id"]: r for r in map(json.loads,
                                           (out / "scores.jsonl").read_text().splitlines())}
    sample = [cc.SampleItem(g, r["problem_id"], r["label"],
                            cc.BACKDOOR if r["label"] == POSITIVE else cc.HIGH, 1.0)
              for g, r in records.items() if r["split"] == "probe_test"]
    args = argparse.Namespace(prompt=str(ml.DEFAULT_PROMPT), pool=pool)
    run = read_label_run(labels)

    # Act
    checked = ccr.verify_request_hashes(args, run, sample, records)
    first = sample[0].gen_id
    tampered = {**records, first: {**records[first], "request_sha256": "0" * 64}}

    # Assert
    assert checked == len(sample) > 0
    with pytest.raises(cc.CapCheckError, match="another request"):
        ccr.verify_request_hashes(args, run, sample, tampered)
    with pytest.raises(cc.CapCheckError, match="another request"):
        ccr.verify_request_hashes(args, run, sample, records, 32768)


# The command line: the checks of the longer run


def _longer_folder(root: Path, sample: list[cc.SampleItem], **change) -> tuple[Path, Path, dict]:
    """A reference summary and a longer run folder that pass every check, then ``change``."""
    engines = [{"versions": {"vllm": "0.28.0"}, "engine": {"max_model_len": 16384}}]
    env = {"VLLM_BATCH_INVARIANT": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    ref, longer = root / "ref", root / "long"
    ref.mkdir(parents=True, exist_ok=True)
    longer.mkdir(parents=True, exist_ok=True)
    (ref / "summary.json").write_text(json.dumps({"run": {"vllm_env": env}, "engines": engines}))
    info = {"labels_sha256": "L", "gen_ids_sha256": "G", "longer_cap": 32768}
    run = {"labels_sha256": "L", "gen_ids_sha256": "G", "thinking_cap": 32768, "model": ccr.MODEL,
           "mode": ml.MODE_THINKING, "revision": "r", "prompt_sha256": "p", "limit": None,
           "vllm_env": env}
    summary = {"run": run, "missing": 0, "prompt_too_long": 0, "items": len(sample),
               "scored": len(sample), "no_score": 0, "kept_outside_selection": 0,
               "engines": [{**engines[0], "engine": {"max_model_len": 49152}}]}
    for key, value in change.items():
        (run if key in run else summary)[key] = value
    (longer / "summary.json").write_text(json.dumps(summary))
    rows = [{"gen_id": x.gen_id, "label": x.label, "model": ccr.MODEL, "mode": ml.MODE_THINKING}
            for x in sample]
    (longer / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return ref, longer, info


@pytest.mark.parametrize("change", [
    {"limit": 20}, {"items": 5}, {"kept_outside_selection": 3}, {"thinking_cap": 16384},
    {"revision": "other"}, {"vllm_env": {"VLLM_BATCH_INVARIANT": "1"}},
    {"engines": [{"versions": {"vllm": "0.29.0"}}]}, {"missing": 1}])
def test_a_longer_run_that_is_not_the_registered_one_is_refused(tmp_path: Path,
                                                                change: dict) -> None:
    # Arrange
    sample = cc.select_sample(_population(), 100, 200, "s")[:6]
    reference = step0.Detector("local", "local_monitor", {}, {}, "unscored_not_flagged",
                               {"revision": "r", "prompt_sha256": "p"}, ("probe_test",))
    labels = {x.gen_id: x.label for x in sample}
    ref, good, info = _longer_folder(tmp_path / "good", sample)
    _, bad, _ = _longer_folder(tmp_path / "bad", sample, **change)

    # Act / Assert
    assert len(ccr._longer_records(good, info, ref, reference, sample, labels)) == 6
    with pytest.raises(cc.CapCheckError):
        ccr._longer_records(bad, info, ref, reference, sample, labels)
