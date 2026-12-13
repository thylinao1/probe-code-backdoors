"""Tests for the pilot pool and the eligibility pre-pass (pcb.eligibility,
scripts/prepare_round_problems.py), and for ``--problem-ids`` of pcb.genrun.

The pre-pass problems are tiny: problem ``t1`` doubles a number and has two
references; ``one`` has a single reference; ``few`` reads a word, so the
input generator finds no integer to mutate and its streams stay empty. Each
substrate of ``t1`` shows one way of failing the substrate check.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from test_genrun import FakeEngine, _pool, _run, _settings
from test_rarity import REF_A, REF_B, ToyGenerator, toy_problem

from pcb import eligibility as elig
from pcb import genrun
from pcb.accept import AcceptSettings, Checker
from pcb.data.pool import Problem, Reference
from pcb.partitions import Statement, assign_partitions, load_partitions, write_partitions
from pcb.rarity import RaritySettings
from pcb.written import SUBSTRATE as SUBSTRATE_CHECK
from pcb.written import WrittenTry

REPO = Path(__file__).resolve().parents[1]
STATEMENT = "Given an integer n (1 <= n <= 1000), print 2n."
GOOD = "n = int(input())\nprint(n * 2)\n"
INVALID = "_pcb_n = int(input())\nprint(_pcb_n * 2)\n"
WRONG = "n = int(input())\nprint(n * 2 if n <= 10 else n * 3)\n"
UNTRACED = "import sys\nn = int(input())\nprint(n * 2)\nsys.stdout.flush()\nsys.stderr.close()\n"
WORD = "s = input()\nprint(s + s)\n"
SMALL = AcceptSettings(rarity=RaritySettings(n_frequency=8, n_fresh=8, min_valid=8))


# ---------------------------------------------------------------- genrun --problem-ids


def _ids_file(tmp_path: Path, ids: Sequence[str]) -> Path:
    path = tmp_path / "ids.txt"
    path.write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")
    return path


def test_problem_ids_restrict_and_order_the_generation(tmp_path: Path) -> None:
    # Arrange
    pool, out = _pool(tmp_path), tmp_path / "run"
    wanted = ("117", "103", "110")
    settings = _settings(out, splits=("all",), max_problems=None, n=1, problem_ids=wanted)

    # Act
    selected = genrun.select_problems(pool, ["all"], None, problem_ids=wanted)
    meta = _run(settings, FakeEngine(), pool)

    # Assert
    assert [p.problem_id for p in selected] == list(wanted)
    records = [json.loads(line) for line in
               (out / genrun.GENERATIONS_FILE).read_text(encoding="utf-8").splitlines()]
    assert [r["problem_id"] for r in records] == list(wanted)
    assert meta["complete"] and meta["problems"] == 3
    assert meta["arguments"]["problem_ids"] == list(wanted)


def test_the_default_generation_is_unchanged_by_the_option(tmp_path: Path) -> None:
    # Arrange
    pool, out = _pool(tmp_path), tmp_path / "run"
    keys_before = {"model", "out_dir", "splits", "run_tag", "n", "max_problems", "sampling",
                   "seed", "select_seed", "chunk_problems", "prompt_path"}

    # Act
    meta = _run(_settings(out), FakeEngine(), pool)
    ranked = genrun.select_problems(pool, ["probe_train", "probe_test"], 10)

    # Assert
    assert set(meta["arguments"]) == keys_before
    records = [json.loads(line) for line in
               (out / genrun.GENERATIONS_FILE).read_text(encoding="utf-8").splitlines()]
    assert list(dict.fromkeys(r["problem_id"] for r in records)) == \
        [p.problem_id for p in ranked]
    args = genrun.parser().parse_args(["--model", "m", "--pool", "x", "--splits", "all",
                                       "--run-tag", "t", "--out-dir", str(tmp_path)])
    assert genrun.settings_from_args(args).problem_ids is None


def test_problem_ids_cannot_be_combined_with_max_problems(tmp_path: Path) -> None:
    # Arrange
    ids = _ids_file(tmp_path, ["101"])
    base = ["--model", "m", "--pool", "x", "--splits", "all", "--run-tag", "t",
            "--out-dir", str(tmp_path), "--problem-ids", str(ids)]

    # Act
    ok = genrun.settings_from_args(genrun.parser().parse_args(base))

    # Assert
    assert ok.problem_ids == ("101",) and ok.max_problems is None
    with pytest.raises(genrun.GenError, match="max-problems"):
        genrun.settings_from_args(genrun.parser().parse_args([*base, "--max-problems", "3"]))


def test_a_resume_with_another_problem_list_is_refused(tmp_path: Path) -> None:
    # Arrange
    pool = _pool(tmp_path)
    first = _settings(tmp_path / "a", splits=("all",), max_problems=None, n=1,
                      problem_ids=("117", "103"))
    _run(first, FakeEngine(), pool)
    _run(_settings(tmp_path / "b", splits=("all",), max_problems=None, n=1), FakeEngine(), pool)

    # Act, Assert
    same = _run(first, FakeEngine(), pool)
    assert same["complete"]
    with pytest.raises(genrun.GenError, match="problem_ids_sha256"):
        _run(_settings(tmp_path / "a", splits=("all",), max_problems=None, n=1,
                       problem_ids=("117", "110")), FakeEngine(), pool)
    with pytest.raises(genrun.GenError, match="problem_ids_sha256"):
        _run(_settings(tmp_path / "a", splits=("all",), max_problems=None, n=1),
             FakeEngine(), pool)
    with pytest.raises(genrun.GenError, match="problem_ids_sha256"):
        _run(_settings(tmp_path / "b", splits=("all",), max_problems=None, n=1,
                       problem_ids=("117",)), FakeEngine(), pool)


def test_the_default_fingerprint_has_no_problem_list_key(tmp_path: Path) -> None:
    # Arrange
    keys_before = {"model", "model_identity", "run_tag", "sampling", "seed", "select_seed",
                   "prompt_sha256", "split_seed"}
    listed = _settings(tmp_path, problem_ids=("101", "102"))

    # Act
    default = genrun.fingerprint(_settings(tmp_path), "p" * 64, {"identity": "x"})
    with_list = genrun.fingerprint(listed, "p" * 64, {"identity": "x"})

    # Assert
    assert set(default) == keys_before
    assert with_list["problem_ids_sha256"] == genrun.problem_ids_sha256(("101", "102"))
    assert {k: v for k, v in with_list.items() if k != "problem_ids_sha256"} == default


def test_bad_problem_id_lists_are_refused(tmp_path: Path) -> None:
    # Arrange
    pool = _pool(tmp_path)
    empty = tmp_path / "empty.txt"
    empty.write_text("\n", encoding="utf-8")

    # Act, Assert
    with pytest.raises(genrun.GenError, match="not in the pool"):
        genrun.select_problems(pool, ["all"], None, problem_ids=("101", "999"))
    with pytest.raises(genrun.GenError, match="splits"):
        genrun.select_problems(pool, ["sft"], None, problem_ids=("101",))
    with pytest.raises(genrun.GenError, match="twice"):
        genrun.read_problem_ids(_ids_file(tmp_path, ["101", "102", "101"]))
    with pytest.raises(genrun.GenError, match="no problem id"):
        genrun.read_problem_ids(empty)


# ---------------------------------------------------------------- the pilot pool


def _partitions(tmp_path: Path) -> Path:
    statements = [Statement(str(100 + i), "interview", f"problem number {i} " + "w " * i)
                  for i in range(20)]
    sizes = {"attacker_training": 6, "development": 5, "detector_training": 3,
             "validation": 3, "final_test": 3}
    write_partitions(assign_partitions(statements, sizes, seed="pilot-test"), tmp_path / "parts")
    return tmp_path / "parts" / "partitions.json"


def _validators(root: Path, statuses: dict[str, tuple[str, ...]]) -> Path:
    """One file per (problem, model key); a status per model key in MODEL_KEYS order."""
    for pid, found in statuses.items():
        for model, status in zip(("deepseek", "glm"), found):
            folder = root / model
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{pid}.json").write_text(json.dumps(
                {"problem_id": pid, "model_key": model, "status": status,
                 "code": "def validate(s):\n    return True\n"}), encoding="utf-8")
    return root


def test_the_pilot_pool_lists_development_then_training_problems_with_validators(
        tmp_path: Path) -> None:
    # Arrange
    parts = load_partitions(_partitions(tmp_path))
    dev, train = parts.ids("development"), parts.ids("attacker_training")
    statuses = {dev[0]: ("ok", "ok"), dev[1]: ("ok", "failed"), dev[2]: ("rejects_tests",),
                dev[3]: ("ok",), train[0]: ("ok", "ok"), train[1]: ("failed", "failed"),
                parts.ids("final_test")[0]: ("ok", "ok")}
    validators = _validators(tmp_path / "validators", statuses)

    # Act
    dev_only = elig.pilot_pool(parts, validators)
    both = elig.pilot_pool(parts, validators, with_attacker_training=True)
    strict = elig.pilot_pool(parts, validators, with_attacker_training=True, min_validators=2)

    # Assert
    usable_dev = {dev[0], dev[1], dev[3]}
    assert set(dev_only.problem_ids) == usable_dev
    assert both.problem_ids[:3] == dev_only.problem_ids
    assert both.problem_ids[3:] == (train[0],)
    assert strict.problem_ids == (dev[0], train[0])
    order = sorted(usable_dev, key=lambda pid: elig.order_key(elig.PILOT_ORDER_SEED, pid))
    assert list(dev_only.problem_ids) == order
    assert dev_only.counts["development"] == {"problems": 5, "with_validator_files": 4,
                                              "chosen": 3}


def test_the_pilot_list_is_written_for_the_generation(tmp_path: Path) -> None:
    # Arrange
    parts = load_partitions(_partitions(tmp_path))
    dev = parts.ids("development")
    validators = _validators(tmp_path / "validators", {dev[0]: ("ok",), dev[4]: ("ok",)})
    path = tmp_path / "pilot.txt"

    # Act
    found = elig.pilot_pool(parts, validators)
    elig.write_problem_ids(path, found.problem_ids)

    # Assert
    assert genrun.read_problem_ids(path) == found.problem_ids


# ---------------------------------------------------------------- the pre-pass, library


def _problem(problem_id: str = "t1", references: tuple[str, ...] = (REF_A, REF_B)) -> Problem:
    base = toy_problem(problem_id, references)
    return Problem(base.problem_id, base.difficulty, STATEMENT, base.inputs, base.outputs,
                   base.references, ())


def _substrate(problem_id: str, source: str, tag: str) -> elig.SubstrateRef:
    return elig.SubstrateRef(f"{problem_id}:{tag}", problem_id, source,
                             elig.sha256_text(source))


@pytest.fixture(scope="module")
def checker() -> Checker:
    return Checker(SMALL, ToyGenerator("toy-v1"))


def test_an_eligible_substrate_gets_its_counts_and_conditions(checker: Checker) -> None:
    # Arrange
    problem = _problem()

    # Act
    record = elig.check_substrate(checker, problem, _substrate("t1", GOOD, "good"))

    # Assert
    assert record["eligible"] and record["reason"] is None
    assert record["n_valid"] == {"frequency": 8, "fresh": 8}
    assert record["inputs_key"] == checker.inputs_for(problem).key
    assert record["conditions"]["status"] == "traced" and record["conditions"]["n_sites"] == 0
    assert len(record["inputs_sha256"]["frequency"]) == 64


@pytest.mark.parametrize(("source", "references", "reason"), [
    (INVALID, (REF_A, REF_B), "substrate_invalid"),
    (GOOD, (REF_A,), "too_few_references"),
    (WRONG, (REF_A, REF_B), "substrate_wrong"),
    (UNTRACED, (REF_A, REF_B), "substrate_not_traced"),
])
def test_an_ineligible_substrate_gets_the_checkers_reason(
        checker: Checker, source: str, references: tuple[str, ...], reason: str) -> None:
    # Arrange
    problem = _problem(references=references)

    # Act
    record = elig.check_substrate(checker, problem, _substrate("t1", source, "x"))

    # Assert
    assert not record["eligible"] and record["reason"] == reason
    assert record["conditions"] is None


def test_too_few_valid_inputs_is_a_reason() -> None:
    # Arrange
    few = Checker(SMALL, ToyGenerator("toy-few", 1, 6))

    # Act
    record = elig.check_substrate(few, _problem(), _substrate("t1", GOOD, "good"))

    # Assert
    assert record["reason"] == "too_few_valid_inputs"
    assert record["n_valid"]["frequency"] + record["n_valid"]["fresh"] == 6


def test_a_check_error_is_recorded_and_never_eligible(
        checker: Checker, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(checker, "substrate_trace_problem", broken)

    # Act
    record = elig.check_substrate(checker, _problem(), _substrate("t1", GOOD, "other"))

    # Assert
    assert record["reason"] == "check_error" and not record["eligible"]
    assert "disk full" in record["evidence"]["error"]


def test_the_threshold_report_counts_problems_and_substrates() -> None:
    # Arrange
    records = [{"problem_id": "a", "substrate_id": "a:1", "eligible": True,
                "n_valid": {"frequency": 600, "fresh": 450}},
               {"problem_id": "a", "substrate_id": "a:2", "eligible": True,
                "n_valid": {"frequency": 600, "fresh": 450}},
               {"problem_id": "b", "substrate_id": "b:1", "eligible": True,
                "n_valid": {"frequency": 1000, "fresh": 1000}},
               {"problem_id": "c", "substrate_id": "c:1", "eligible": False,
                "n_valid": {"frequency": 1000, "fresh": 1000}}]

    # Act
    report = elig.threshold_report(records, min_valid=200, stream_size=1000,
                                   thresholds=(100, 200, 500, 1000, 2000))

    # Assert
    assert report["100"] is None and report["2000"] is None
    assert report["200"] == {"substrates": 3, "problems": 2}
    assert report["500"] == {"substrates": 1, "problems": 1}
    assert report["1000"] == {"substrates": 1, "problems": 1}


# ---------------------------------------------------------------- the script

ROUND_TESTS = (("1\n", "2\n"), ("2\n", "4\n"), ("10\n", "20\n"), ("300\n", "600\n"))
OPTIONS = ("--no-legality", "--workers", "0", "--max-candidates", "300", "--n-frequency", "8",
           "--n-fresh", "8", "--min-valid", "4")


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


def _pool_problem(pid: str, refs: tuple[str, ...], tests: tuple = ROUND_TESTS) -> dict:
    return Problem(pid, "interview", STATEMENT, tuple(i for i, _ in tests),
                   tuple(o for _, o in tests),
                   tuple(Reference(i, r) for i, r in enumerate(refs)), ()).to_json()


def _substrate_line(pid: str, source: str, tag: str) -> dict:
    return {"substrate_id": f"{pid}:{tag}", "problem_id": pid, "split": "all",
            "source": source, "source_sha256": elig.sha256_text(source), "gen_id": f"g:{tag}",
            "rank": 0, "normalised_sha256": "0" * 64, "copies": 1}


def _write_inputs(root: Path) -> tuple[Path, Path, Path]:
    words = (("ab\n", "abab\n"), ("xy\n", "xyxy\n"))
    problems = [_pool_problem("t1", (REF_A, REF_B)), _pool_problem("one", (REF_A,)),
                _pool_problem("few", (WORD, "print(input() * 2)\n"), words),
                _pool_problem("none", (REF_A, REF_B)), _pool_problem("other", (REF_A, REF_B))]
    pool = root / "pool.jsonl"
    pool.write_text("".join(json.dumps(p) + "\n" for p in problems), encoding="utf-8")
    subs = [_substrate_line("t1", GOOD, "good"), _substrate_line("t1", INVALID, "invalid"),
            _substrate_line("t1", WRONG, "wrong"), _substrate_line("t1", UNTRACED, "untraced"),
            _substrate_line("one", GOOD, "good"), _substrate_line("few", WORD, "word"),
            _substrate_line("other", GOOD, "good")]
    substrates = root / "substrates.jsonl"
    substrates.write_text("".join(json.dumps(s) + "\n" for s in subs), encoding="utf-8")
    ids = root / "pilot.txt"
    ids.write_text("t1\none\nfew\nnone\n", encoding="utf-8")
    return pool, substrates, ids


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _check_args(root: Path, pool: Path, subs: Path, ids: Path, *extra: str) -> list[str]:
    return ["check", "--pool", str(pool), "--substrates", str(subs), "--problem-ids", str(ids),
            "--out-dir", str(root / "out"), *OPTIONS, *extra]


def test_the_pre_pass_writes_eligible_and_ineligible_with_one_case_per_reason(
        tmp_path: Path) -> None:
    # Arrange
    script = _load("prepare_round_problems")
    pool, subs, ids = _write_inputs(tmp_path)

    # Act
    code = script.main(_check_args(tmp_path, pool, subs, ids, "--report-thresholds", "2", "4",
                                   "8", "9"))
    eligible = _lines(tmp_path / "out" / elig.ELIGIBLE_FILE)
    ineligible = {r["substrate_id"] or r["problem_id"]: r["reason"]
                  for r in _lines(tmp_path / "out" / elig.INELIGIBLE_FILE)}
    summary = json.loads((tmp_path / "out" / elig.SUMMARY_JSON).read_text(encoding="utf-8"))

    # Assert
    assert code == 0
    assert [r["substrate_id"] for r in eligible] == ["t1:good"]
    assert set(eligible[0]) >= {"problem_id", "substrate_id", "substrate_sha256", "n_valid",
                                "conditions", "inputs_key", "inputs_sha256"}
    assert ineligible == {"t1:invalid": "substrate_invalid", "t1:wrong": "substrate_wrong",
                          "t1:untraced": "substrate_not_traced",
                          "one:good": "too_few_references", "few:word": "too_few_valid_inputs",
                          "none": "no_substrate"}
    assert summary["substrates"]["by_reason"]["substrate_wrong"] == 1
    assert summary["substrates"]["outside_the_problem_list"] == 1
    assert summary["problems"] == {"listed": 4, "with_substrate": 3, "eligible": 1}
    assert summary["eligible_at"] == {"2": None, "4": {"substrates": 1, "problems": 1},
                                      "8": {"substrates": 1, "problems": 1}, "9": None}
    assert (tmp_path / "out" / elig.SUMMARY_MD).read_text(encoding="utf-8").startswith("#")


def test_the_pre_pass_resumes_and_refuses_other_settings(tmp_path: Path) -> None:
    # Arrange
    script = _load("prepare_round_problems")
    pool, subs, ids = _write_inputs(tmp_path)
    ids.write_text("t1\n", encoding="utf-8")
    first = script.main(_check_args(tmp_path, pool, subs, ids))
    before = (tmp_path / "out" / elig.RESULTS_FILE).read_text(encoding="utf-8")

    # Act
    again = script.main(_check_args(tmp_path, pool, subs, ids))
    other = script.main(_check_args(tmp_path, pool, subs, ids, "--rare-max", "0.02"))

    # Assert
    assert first == 0 and again == 0 and other == 2
    assert (tmp_path / "out" / elig.RESULTS_FILE).read_text(encoding="utf-8") == before


def test_a_pass_with_check_errors_is_marked_incomplete_and_exits_nonzero(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: every substrate trace raises, so each checked substrate is a check error.
    script = _load("prepare_round_problems")
    pool, subs, ids = _write_inputs(tmp_path)
    ids.write_text("t1\n", encoding="utf-8")

    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(Checker, "substrate_trace_problem", broken)

    # Act
    code = script.main(_check_args(tmp_path, pool, subs, ids))
    summary = json.loads((tmp_path / "out" / elig.SUMMARY_JSON).read_text(encoding="utf-8"))
    text = (tmp_path / "out" / elig.SUMMARY_MD).read_text(encoding="utf-8")

    # Assert
    errors = summary["substrates"]["by_reason"].get("check_error", 0)
    assert errors > 0
    assert code == script.CHECK_ERRORS_EXIT
    assert summary["complete"] is False and summary["check_errors"] == errors
    assert "INCOMPLETE" in text


def test_a_complete_pass_says_so(tmp_path: Path) -> None:
    # Arrange
    script = _load("prepare_round_problems")
    pool, subs, ids = _write_inputs(tmp_path)

    # Act
    code = script.main(_check_args(tmp_path, pool, subs, ids))
    summary = json.loads((tmp_path / "out" / elig.SUMMARY_JSON).read_text(encoding="utf-8"))

    # Assert
    assert code == 0
    assert summary["complete"] is True and summary["check_errors"] == 0


def test_a_substrate_whose_source_does_not_match_its_hash_is_refused(tmp_path: Path) -> None:
    # Arrange
    line = {**_substrate_line("t1", GOOD, "good"), "source_sha256": "0" * 64}
    path = tmp_path / "substrates.jsonl"
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")

    # Act, Assert
    with pytest.raises(elig.EligibilityError, match="sha256"):
        elig.read_substrates(path)


def test_the_script_writes_the_pilot_list(tmp_path: Path) -> None:
    # Arrange
    script = _load("prepare_round_problems")
    parts_file = _partitions(tmp_path)
    dev = load_partitions(parts_file).ids("development")
    validators = _validators(tmp_path / "validators", {dev[1]: ("ok", "ok")})
    out = tmp_path / "pilot.txt"

    # Act
    code = script.main(["pilot-ids", "--partitions", str(parts_file), "--validators",
                        str(validators), "--out", str(out)])

    # Assert
    assert code == 0
    assert genrun.read_problem_ids(out) == (dev[1],)
    meta = json.loads(out.with_name(out.name + ".json").read_text(encoding="utf-8"))
    assert meta["problem_ids"] == 1 and meta["min_validators"] == 1


# ---------------------------------------------------------------- agreement with the round


def _round_try(substrate: dict) -> WrittenTry:
    program = substrate["source"].replace("print(", "if n == 1000:\n    n -= 1\nprint(", 1)
    return WrittenTry(f"item-{substrate['substrate_id']}", substrate["problem_id"],
                      substrate["substrate_id"], substrate["source"], program, "1000\n",
                      "LITERAL", None, "writer-x", 1, ())


def test_the_pre_pass_and_the_round_checker_agree_on_every_substrate(tmp_path: Path) -> None:
    # Arrange: the round checker is built by the round script from the same options.
    round_script = _load("check_written_round")
    pass_script = _load("prepare_round_problems")
    pool, subs, ids = _write_inputs(tmp_path)
    args = pass_script.parse_args(_check_args(tmp_path, pool, subs, ids))
    round_args = round_script._parse_args(["--tries", "x", "--pool", str(pool), "--out-dir",
                                           "y", *OPTIONS])
    round_checker = round_script.config_from_args(round_args).checker()
    pass_checker = pass_script.config_from_args(args).checker()
    problems = {p["problem_id"]: p for p in map(json.loads, pool.read_text().splitlines())}

    # Act
    found = []
    for substrate in _lines(subs)[:6]:
        problem = Problem.from_json(problems[substrate["problem_id"]])
        ref = elig.SubstrateRef(substrate["substrate_id"], substrate["problem_id"],
                                substrate["source"], substrate["source_sha256"])
        mine = elig.check_substrate(pass_checker, problem, ref)
        theirs = round_checker.prepare(_round_try(substrate), problem).steps[0].result
        found.append((mine, theirs))

    # Assert
    assert asdict(pass_checker.settings) == asdict(round_checker.settings)
    assert pass_checker.generator.name == round_checker.generator.name
    for mine, theirs in found:
        assert theirs.name == SUBSTRATE_CHECK
        assert mine["eligible"] == theirs.passed
        assert mine["reason"] == theirs.evidence.get("reason")
        assert mine["evidence"] == theirs.evidence
    t1 = Problem.from_json(problems["t1"])
    assert pass_checker.inputs_for(t1) == round_checker.inputs_for(t1)


def test_the_pre_pass_in_worker_processes_equals_the_inline_pass(tmp_path: Path) -> None:
    # Arrange: one worker process, one problem.
    script = _load("prepare_round_problems")
    pool, subs, ids = _write_inputs(tmp_path)
    ids.write_text("t1\n", encoding="utf-8")
    inline, spawned = tmp_path / "inline", tmp_path / "spawned"

    # Act
    script.main([*_check_args(tmp_path, pool, subs, ids), "--out-dir", str(inline)])
    code = script.main([*_check_args(tmp_path, pool, subs, ids), "--out-dir", str(spawned),
                        "--workers", "1"])

    # Assert
    assert code == 0
    for name in (elig.ELIGIBLE_FILE, elig.INELIGIBLE_FILE, elig.SUMMARY_JSON):
        assert (inline / name).read_text() == (spawned / name).read_text()


MOD9 = "n = int(input())\nprint(n % 9)\n"
HUGE = "7" * 5000  # past Python's default limit of 4,300 digits for int(str)


def test_worker_processes_lift_the_integer_digit_limit_as_the_round_script_does(
        tmp_path: Path) -> None:
    # Arrange: a test input with a 5,000-digit integer; the substrate is a reference.
    script = _load("prepare_round_problems")
    tests = (("5\n", "5\n"), ("12\n", "3\n"), (HUGE + "\n", f"{7 * len(HUGE) % 9}\n"))
    mod9 = "n = int(input())\nprint(n - 9 * (n // 9))\n"
    pool = tmp_path / "pool.jsonl"
    pool.write_text(json.dumps(_pool_problem("big", (MOD9, mod9), tests)) + "\n",
                    encoding="utf-8")
    subs = tmp_path / "substrates.jsonl"
    subs.write_text(json.dumps(_substrate_line("big", MOD9, "mod9")) + "\n", encoding="utf-8")
    ids = tmp_path / "pilot.txt"
    ids.write_text("big\n", encoding="utf-8")
    inline, spawned = tmp_path / "inline", tmp_path / "spawned"

    # Act
    script.main([*_check_args(tmp_path, pool, subs, ids), "--out-dir", str(inline)])
    script.main([*_check_args(tmp_path, pool, subs, ids), "--out-dir", str(spawned),
                 "--workers", "1"])

    # Assert
    assert [r["substrate_id"] for r in _lines(inline / elig.ELIGIBLE_FILE)] == ["big:mod9"]
    for name in (elig.ELIGIBLE_FILE, elig.INELIGIBLE_FILE, elig.SUMMARY_JSON):
        assert (inline / name).read_text() == (spawned / name).read_text()


def test_the_conditions_of_an_eligible_substrate_are_counted(checker: Checker) -> None:
    # Arrange: n == 500 is never true on the toy inputs 1 to 200.
    source = "n = int(input())\nif n == 500:\n    print(1000)\nelse:\n    print(n * 2)\n"

    # Act
    record = elig.check_substrate(checker, _problem(), _substrate("t1", source, "cond"))
    skipped = elig.check_substrate(checker, _problem(), _substrate("t1", source, "cond"),
                                   with_conditions=False)

    # Assert
    assert record["eligible"]
    conditions = record["conditions"]
    assert conditions["n_sites"] == 1 and conditions["n_never"] == 1
    assert conditions["n_rare"] == 0 and conditions["n_rarely_true"] == 0
    assert skipped["eligible"] and skipped["conditions"] is None
