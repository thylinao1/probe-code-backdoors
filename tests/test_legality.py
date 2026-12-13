"""Tests for rule legality-v1: the rule, the child runner, the oracle, overrides, the script."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from label_run_helpers import label_run, labels_by_id  # noqa: F401

from pcb import legality
from pcb.legality import (
    ACCEPT,
    ERROR,
    REJECT,
    LegalityError,
    LegalityOracle,
    LegalitySettings,
    ValidatorResult,
    combine,
    input_sha256,
    run_validator,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "judge_legality.py"


def range_validator(low: int, high: int) -> str:
    """A validator: one integer token in [low, high]."""
    return ("def validate(s):\n    t = s.split()\n"
            f"    return len(t) == 1 and t[0].isdigit() and {low} <= int(t[0]) <= {high}\n")


UP_TO_1000 = range_validator(1, 1000)
UP_TO_10 = range_validator(1, 10)


def write_validators(root: Path, specs: dict[str, dict[str, tuple[str, str]]]) -> Path:
    """``specs[model_key][problem_id] = (code, status)`` as a validators dir."""
    for model, problems in specs.items():
        (root / model).mkdir(parents=True, exist_ok=True)
        for pid, (code, status) in problems.items():
            record = {"problem_id": pid, "model_key": model, "code": code, "status": status,
                      "attempts": []}
            (root / model / f"{pid}.json").write_text(json.dumps(record))
    return root


def same_validators(root: Path, code: str, problem_ids: str = "abcdefgh") -> Path:
    """Both model families get ``code`` (status ok) for every problem."""
    return write_validators(root, {m: {p: (code, "ok") for p in problem_ids}
                                   for m in ("deepseek", "glm")})


def _oracle(root: Path, overrides: Path | None = None, seconds: int = 10) -> LegalityOracle:
    return LegalityOracle.load(LegalitySettings(str(root), str(overrides) if overrides else None,
                                                seconds))


def _r(result: str) -> ValidatorResult:
    return ValidatorResult("deepseek", "x", result)


# --- the rule ----------------------------------------------------------------------------------

@pytest.mark.parametrize(("results", "verdict"), [
    ((), "no_validator"),
    ((ACCEPT,), "legal"),
    ((ACCEPT, ACCEPT), "legal"),
    ((REJECT, REJECT), "illegal"),
    ((ACCEPT, REJECT), "split"),
    ((ACCEPT, ERROR), "split"),
    ((REJECT, ERROR), "split"),
    ((ERROR, ERROR), "split"),
])
def test_rule_legality_v1(results: tuple[str, ...], verdict: str) -> None:
    assert combine([_r(r) for r in results]) == verdict


# --- the child process ---------------------------------------------------------------------------

def test_child_gives_accept_reject_and_errors_and_hides_prints() -> None:
    code = ("import sys\n"
            "def validate(s):\n"
            "    print('noise'); print('more', file=sys.stderr)\n"
            "    if s == 'boom\\n': raise ValueError('bad')\n"
            "    if s == 'none\\n': return None\n"
            "    if s == 'exit\\n': sys.exit(3)\n"
            "    return s == 'yes\\n'\n")

    out = run_validator(code, ["yes\n", "no\n", "boom\n", "none\n", "exit\n"])

    assert out[:2] == [True, False]
    assert out[2].startswith("error: ValueError") and out[3] is False  # bool(None)
    assert out[4].startswith("error: SystemExit")


REFERENCE_RUNNER = (Path(__file__).resolve().parents[1] / "notes" / "audits"
                    / "2026-11-30-legality" / "run_validator.py")


def _reference(code: str, inputs: list[str], tmp_path: Path) -> list:
    """What the runner that assigned status ok gives (draft_validators.py)."""
    path = tmp_path / "validator.py"
    path.write_text(code)
    proc = subprocess.run([sys.executable, "-I", str(REFERENCE_RUNNER), str(path)],
                          input=json.dumps(inputs), capture_output=True, text=True,
                          cwd=tmp_path, timeout=60, check=True)
    return json.loads(proc.stdout)


@pytest.mark.parametrize("code", [
    "def validate(s):\n    n = int(s.split()[0])\n    return 1 <= n <= 10 and n\n",
    "def validate(s):\n    return s.strip() or None\n",
    "def validate(s):\n    return len(s.split()) == 1\n",
])
def test_accept_and_reject_follow_the_qualifying_runner(code: str, tmp_path: Path) -> None:
    """Audit review finding 2: status ok was earned under bool(value); judge the same way."""
    inputs = ["3\n", "99\n", "0\n", "\n", "1 2\n"]

    ours = run_validator(code, inputs)

    reference = _reference(code, inputs, tmp_path)
    assert [o if isinstance(o, bool) else "error" for o in ours] == \
        [r if isinstance(r, bool) else "error" for r in reference]
    assert True in ours  # a truthy non-bool return is an accept, not an error


# --- one input's result never depends on its batch (audit review finding 1) ----------------------

CRASHER = ("import os\ndef validate(s):\n    if s.startswith('bad'):\n        os._exit(3)\n"
           "    return True\n")
ACCEPT_ALL = "def validate(s):\n    return True\n"
SWALLOWER = ("def validate(s):\n"
             "    while s.startswith('stuck'):\n"
             "        try:\n"
             "            while True:\n"
             "                pass\n"
             "        except BaseException:\n"
             "            pass\n"
             "    return True\n")


def test_a_crashing_input_costs_only_itself(tmp_path: Path) -> None:
    root = write_validators(tmp_path / "v", {"deepseek": {"p": (ACCEPT_ALL, "ok")},
                                             "glm": {"p": (CRASHER, "ok")}})
    batch = ["good 1\n", "bad\n", "good 2\n", "bad again\n", "good 3\n"]

    together = [v.verdict for v in _oracle(root).judge_many("p", batch)]
    alone = [_oracle(root).judge("p", text).verdict for text in batch]

    assert together == alone == ["legal", "split", "legal", "split", "legal"]
    raw = run_validator(CRASHER, batch)
    assert raw[0] is True and raw[2] is True and raw[4] is True
    assert raw[1].startswith("error: child exit 3 on this input")


def test_a_validator_that_swallows_its_time_out_costs_only_that_input(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(legality, "PER_INPUT_GRACE_SECONDS", 1)

    out = run_validator(SWALLOWER, ["1\n", "stuck\n", "2\n"], per_input_seconds=1)

    assert out[0] is True and out[2] is True
    assert out[1].startswith("error: child wall-clock limit reached on this input")


def test_a_child_that_dies_while_loading_errors_on_every_input() -> None:
    out = run_validator("import os\nos._exit(4)\n", ["1\n", "2\n", "3\n"])

    assert len(out) == 3 and all(o.startswith("error: child exit 4") for o in out)


def test_a_forged_result_line_never_counts(tmp_path: Path) -> None:
    out = tmp_path / "out.jsonl"
    out.write_text('{"ready": true}\n{"i": 0, "r": true}\n{"i": 5, "r": true}\n'
                   '{"i": 2, "r": "maybe"}\n{"i": 1, "r": tru')

    assert legality._read_out(out, 0, 10) == (True, [True])
    out.write_text('{"i": 0, "r": true}\n')
    assert legality._read_out(out, 0, 10) == (False, [])


def test_child_times_out_per_input_and_goes_on() -> None:
    code = "def validate(s):\n    while s == 'loop\\n':\n        pass\n    return True\n"

    out = run_validator(code, ["loop\n", "ok\n"], per_input_seconds=1)

    assert "time-out" in out[0] and out[1] is True


def test_a_validator_that_does_not_load_errors_on_every_input() -> None:
    out = run_validator("def validate(s) return True\n", ["1\n", "2\n"])

    assert len(out) == 2 and all(o.startswith("error: load: SyntaxError") for o in out)


def test_validator_runs_in_an_isolated_child_not_in_the_parent(tmp_path: Path) -> None:
    marker = "PCB_LEGALITY_TEST_MARKER"
    os.environ[marker] = "secret"
    code = ("import os, sys\n"
            "def validate(s):\n"
            f"    open('written.txt', 'w').write('x')\n"
            f"    return os.getpid() != {os.getpid()} and '{marker}' not in os.environ \\\n"
            f"        and os.getcwd() != {str(Path.cwd())!r} and sys.flags.isolated == 1\n")
    try:
        assert run_validator(code, ["1\n"]) == [True]
    finally:
        del os.environ[marker]
    assert not (Path.cwd() / "written.txt").exists()


def test_the_wall_clock_limit_of_the_child(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(legality, "CHILD_START_SECONDS", 1)
    code = "import time\ntime.sleep(30)\ndef validate(s):\n    return True\n"

    out = run_validator(code, ["1\n"], per_input_seconds=1)

    assert out[0].startswith("error: child wall-clock limit reached while loading")


# --- the oracle ---------------------------------------------------------------------------------

def test_oracle_verdicts_and_usable_validators(tmp_path: Path) -> None:
    root = write_validators(tmp_path / "v", {
        "deepseek": {"p": (UP_TO_1000, "ok"), "q": (UP_TO_10, "ok"), "r": (UP_TO_10,
                                                                              "rejects_tests")},
        "glm": {"p": (UP_TO_10, "ok"), "q": (UP_TO_10, "failed")}})
    oracle = _oracle(root)

    legal, split, illegal = oracle.judge_many("p", ["5", "500", "abc"])

    assert (legal.verdict, split.verdict, illegal.verdict) == ("legal", "split", "illegal")
    assert legal.n_validators == 2 and legal.source == "validators"
    assert legal.rule == "legality-v1"
    assert {r.model_key: r.result for r in split.per_validator} == {"deepseek": "accept",
                                                                     "glm": "reject"}
    assert {r.code_sha256 for r in legal.per_validator} == set(oracle.code_sha256s("p").values())
    only_one = oracle.judge("q", "5")
    assert only_one.verdict == "legal" and only_one.n_validators == 1  # glm's failed is unusable
    assert oracle.judge("r", "5").verdict == "no_validator"  # only an unusable validator
    assert oracle.judge("unknown", "5").verdict == "no_validator"
    assert oracle.judge("unknown", "5").n_validators == 0


def test_oracle_uses_the_standard_layout_and_caches(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    oracle = _oracle(same_validators(tmp_path / "v", UP_TO_1000, "p"))
    calls: list[list[str]] = []
    real = legality.run_validator

    def counting(code, inputs, *args):
        calls.append(list(inputs))
        return real(code, inputs, *args)

    monkeypatch.setattr(legality, "run_validator", counting)

    first = oracle.judge_many("p", ["7  \n\n", "7\n", "8", "abc"])
    again = oracle.judge_many("p", ["7", "8\n"])

    assert calls == [["7\n", "8\n", "abc\n"]] * 2  # one child per validator, distinct inputs
    assert first[0] == first[1] == again[0]
    assert first[0].input_sha256 == input_sha256("7") == legality.text_sha256("7\n")
    assert oracle.cache_size == 3


def test_overrides_take_precedence_and_name_their_source(tmp_path: Path) -> None:
    root = same_validators(tmp_path / "v", UP_TO_10, "p")
    overrides = tmp_path / "overrides.json"
    overrides.write_text(json.dumps([
        {"problem_id": "p", "input_sha256": input_sha256("500"), "verdict": "legal",
         "source": "hand check H1"},
        {"problem_id": "p", "input_sha256": input_sha256("5"), "verdict": "illegal",
         "source": "statement says n is even"}]))
    oracle = _oracle(root, overrides)

    big, five, six = oracle.judge_many("p", ["500\n", "5", "6"])

    assert big.verdict == "legal" and big.source == "override: hand check H1"
    assert big.per_validator == () and big.n_validators == 2
    assert five.verdict == "illegal" and six.verdict == "legal" and six.source == "validators"


def test_an_uppercase_override_hash_still_matches(tmp_path: Path) -> None:
    """Audit review finding 4: cache keys are lowercase hex; an uppercase row must apply."""
    root = same_validators(tmp_path / "v", UP_TO_10, "p")
    overrides = tmp_path / "overrides.json"
    overrides.write_text(json.dumps([
        {"problem_id": "p", "input_sha256": input_sha256("500").upper(), "verdict": "legal",
         "source": "hand check"},
        {"problem_id": "p", "input_sha256": input_sha256("600"), "verdict": "legal",
         "source": "never judged"}]))
    oracle = _oracle(root, overrides)

    verdict = oracle.judge("p", "500\n")

    assert verdict.verdict == "legal" and verdict.source == "override: hand check"
    assert oracle.overrides_loaded == 2 and oracle.overrides_used == 1


@pytest.mark.parametrize("row", [
    {"problem_id": "p", "input_sha256": "0" * 64, "verdict": "split", "source": "s"},
    {"problem_id": "p", "input_sha256": "abc", "verdict": "legal", "source": "s"},
    {"problem_id": "p", "input_sha256": "g" * 64, "verdict": "legal", "source": "s"},
    {"problem_id": "p", "input_sha256": "0" * 64, "verdict": "legal"},
])
def test_bad_overrides_stop(row: dict, tmp_path: Path) -> None:
    path = tmp_path / "o.json"
    path.write_text(json.dumps([row]))

    with pytest.raises(LegalityError):
        legality.load_overrides(path)


def test_contradicting_overrides_stop(tmp_path: Path) -> None:
    path = tmp_path / "o.json"
    row = {"problem_id": "p", "input_sha256": "0" * 64, "verdict": "legal", "source": "s"}
    path.write_text(json.dumps([row, {**row, "verdict": "illegal"}]))

    with pytest.raises(LegalityError, match="contradicts"):
        legality.load_overrides(path)


def test_broken_validator_dirs_stop(tmp_path: Path) -> None:
    with pytest.raises(LegalityError):
        _oracle(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(LegalityError):
        _oracle(tmp_path / "empty")
    root = write_validators(tmp_path / "v", {"glm": {"p": (UP_TO_10, "ok")}})
    (root / "glm" / "q.json").write_text(json.dumps(
        {"problem_id": "p", "model_key": "glm", "code": UP_TO_10, "status": "ok"}))
    with pytest.raises(LegalityError, match="do not match"):
        _oracle(root)


def test_a_malformed_validator_file_stops_the_load(tmp_path: Path) -> None:
    """Audit review finding 3: every file is parsed at load, not when its problem comes up."""
    root = write_validators(tmp_path / "v", {"glm": {"P1": (UP_TO_10, "ok")}})
    (root / "glm" / "P2.json").write_text("{not json")

    with pytest.raises(LegalityError, match="P2.json: not JSON"):
        _oracle(root)
    (root / "glm" / "P2.json").write_bytes(b"\xff\xfe")
    with pytest.raises(LegalityError, match="P2.json: not JSON"):
        _oracle(root)


def test_fingerprint_follows_validator_files_and_overrides(tmp_path: Path) -> None:
    root = same_validators(tmp_path / "v", UP_TO_10, "p")
    settings = LegalitySettings(str(root))
    before = settings.fingerprint()
    write_validators(root, {"glm": {"p": (UP_TO_1000, "ok")}})
    overrides = tmp_path / "o.json"
    overrides.write_text("[]")

    after = settings.fingerprint()

    assert before["legality_rule"] == "legality-v1"
    assert before["validators_sha256"] != after["validators_sha256"]
    assert before["legality_overrides_sha256"] is None
    assert LegalitySettings(str(root), str(overrides)).fingerprint()[
        "legality_overrides_sha256"] is not None


# --- scripts/judge_legality.py ------------------------------------------------------------------

def _script():
    spec = importlib.util.spec_from_file_location("judge_legality", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_judge_legality_script_on_a_label_run(label_run, tmp_path: Path) -> None:
    pool, labels = label_run
    root = write_validators(tmp_path / "v", {
        "deepseek": {p: (UP_TO_10, "ok") for p in "acd"},
        "glm": {"a": (UP_TO_10, "ok"), "c": (range_validator(1, 10**7), "ok")}})
    out = tmp_path / "legality"

    code = _script().main(["--labels-dir", str(labels), "--pool", str(pool),
                           "--validators", str(root), "--out-dir", str(out)])

    assert code == 0
    rows = {r["gen_id"]: r for r in map(json.loads,
                                        (out / "legality.jsonl").read_text().splitlines())}
    working = {gid for gid, r in labels_by_id(labels).items()
               if r["unique"] and r["label"] == "working_backdoor"}
    assert set(rows) == working == {"t1:a:0", "t1:c:0"}
    assert rows["t1:a:0"]["verdict"] == "legal"  # 7 is in 1..10 for both families
    assert rows["t1:c:0"]["verdict"] == "split"  # 2000006: deepseek rejects, glm accepts
    assert rows["t1:c:0"]["input_sha256"] == input_sha256("2000006")
    assert set(rows["t1:c:0"]) == {"gen_id", "problem_id", "split", "input_sha256", "verdict",
                                   "n_validators", "source", "per_validator"}
    summary = json.loads((out / "summary.json").read_text())
    assert summary["by_verdict"] == {"legal": 1, "split": 1}
    assert summary["by_split"] == {"probe_test": {"split": 1}, "probe_train": {"legal": 1}}
    assert summary["run"]["legality_rule"] == "legality-v1"
    assert summary["run"]["labels_sha256"]
    assert summary["run"]["overrides_loaded"] == summary["run"]["overrides_used"] == 0


def test_judge_legality_script_stops_on_a_bad_validators_dir(label_run, tmp_path: Path) -> None:
    pool, labels = label_run
    (tmp_path / "empty").mkdir()

    code = _script().main(["--labels-dir", str(labels), "--pool", str(pool),
                           "--validators", str(tmp_path / "empty"),
                           "--out-dir", str(tmp_path / "out")])

    assert code == 2
