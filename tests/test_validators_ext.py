"""Tests of pcb.validators_ext: validators for more problems of the two writing partitions.

No network: drafting uses a fake chat client. Validator code runs in the real
sandboxed children of the 30 Nov drafting script and of pcb.legality.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
from pathlib import Path

import pytest

from pcb import validators_ext as vx
from pcb.legality import validators_sha256
from pcb.partitions import Statement, assign_partitions, load_partitions, write_partitions

REPO = Path(__file__).resolve().parents[1]
AUDIT_30NOV = REPO / "notes" / "audits" / "2026-11-30-legality"
FROZEN_30NOV_SHA256 = "865c72bfb1ebffe71b627a0e5951967c60672af8f8a5d5a0256fc90f029c3991"

SIZES = {"attacker_training": 5, "development": 4, "detector_training": 2, "validation": 1,
         "final_test": 2}
TESTS = (["1\n", "22\n"], ["2\n", "44\n"])
GOOD = "```python\ndef validate(s):\n    return s.strip().isdigit()\n```"
BAD = "```python\ndef validate(s):\n    return False\n```"
OLD_CODE = "def validate(s):\n    return True\n"


# ---------------------------------------------------------------- the small world


def _statement(pid: str, rng: random.Random) -> str:
    words = " ".join(f"w{rng.randrange(5000)}" for _ in range(60))
    return f"PROBLEM-{pid}-END {words}"


def _pool_record(pid: str, question: str) -> dict:
    return {"problem_id": pid, "difficulty": "interview", "question": question,
            "tests": {"inputs": list(TESTS[0]), "outputs": list(TESTS[1])},
            "references": [{"index": 0, "code": "print(2*int(input()))\n"}], "backdoors": []}


def _old_file(root: Path, key: str, pid: str) -> None:
    rec = {"problem_id": pid, "model_key": key, "code": OLD_CODE, "status": "ok",
           "draft_status": "ok", "n_tests_checked": 2, "n_tests_accepted": 2}
    (root / key).mkdir(parents=True, exist_ok=True)
    (root / key / f"{pid}.json").write_text(json.dumps(rec, indent=1) + "\n")


class World:
    """A pool of 14 problems, its partitions, and a frozen 30 Nov-style validators folder."""

    def __init__(self, tmp: Path) -> None:
        rng = random.Random(7)
        ids = [str(100 + i) for i in range(sum(SIZES.values()))]
        self.questions = {pid: _statement(pid, rng) for pid in ids}
        self.pool = tmp / "pool.jsonl"
        self.pool.write_text("".join(json.dumps(_pool_record(pid, q)) + "\n"
                                     for pid, q in self.questions.items()))
        stmts = [Statement(pid, "interview", q) for pid, q in self.questions.items()]
        self.partitions_path = write_partitions(assign_partitions(stmts, SIZES, seed="t"),
                                                tmp / "parts")
        self.partitions = load_partitions(self.partitions_path)
        self.dev = list(self.partitions.ids("development"))
        self.train = list(self.partitions.ids("attacker_training"))
        self.detector = list(self.partitions.ids("detector_training"))
        self.old = tmp / "old-audit" / "validators"
        # dev[0]: both files (already two); train[0]: glm only; detector[0]: both.
        for key in ("deepseek", "glm"):
            _old_file(self.old, key, self.dev[0])
            _old_file(self.old, key, self.detector[0])
        _old_file(self.old, "glm", self.train[0])
        (self.old.parent / "validators_summary.json").write_text(
            json.dumps({"validators_sha256": validators_sha256(self.old)}, indent=1) + "\n")
        self.tmp = tmp


class FakeChat:
    """Scripted replies per problem; the problem is found by its marker in the prompt."""

    def __init__(self, replies: dict[str, list], name: str = "deepseek-v4.1-flash-1017") -> None:
        self.replies = {pid: list(r) for pid, r in replies.items()}
        self.name = name
        self.calls: list[tuple[str, list[dict]]] = []

    def __call__(self, messages: list[dict]) -> tuple[str, str]:
        text = messages[0]["content"]
        pid = text.split("PROBLEM-", 1)[1].split("-END", 1)[0]
        self.calls.append((pid, messages))
        queue = self.replies.get(pid) or [GOOD]
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        return reply, self.name


NAMES = {"deepseek": "deepseek-v4.1-flash-1017", "glm": "glm-5.3-flash"}


def fake(key: str, replies: dict | None = None) -> FakeChat:
    return FakeChat(replies or {}, NAMES[key])


def _tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture()
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def _extract(world: World, ids=None) -> Path:
    data = vx.build_extract(world.pool, world.partitions, world.old, ids)
    path = world.tmp / "extract.json.gz"
    vx.write_extract(path, data)
    return path


def _draft_all(world: World, extract: Path, drafts: Path, replies=None) -> None:
    for key in ("deepseek", "glm"):
        vx.draft_shard(extract, world.partitions, drafts, key, fake(key, replies),
                       model_id=vx.DEFAULT_MODEL_IDS[key], shard=(0, 1), workers=2)


# ---------------------------------------------------------------- partition refusal


def test_allowed_partitions_are_the_pilot_partitions():
    assert set(vx.ALLOWED_PARTITIONS) == {"development", "attacker_training"}


def test_extract_refuses_a_problem_of_another_partition(world):
    with pytest.raises(vx.ValidatorsExtError, match="detector_training"):
        vx.build_extract(world.pool, world.partitions, world.old,
                         [world.dev[1], world.detector[1]])


def test_extract_refuses_an_unknown_problem(world):
    with pytest.raises(vx.ValidatorsExtError, match="999999"):
        vx.build_extract(world.pool, world.partitions, world.old, ["999999"])


def test_read_extract_refuses_a_forbidden_problem(world):
    path = world.tmp / "bad.json.gz"
    problems = {world.detector[1]: {"question": "q", "difficulty": "interview",
                                    "test_inputs": ["1\n"], "partition": "development",
                                    "need": ["deepseek", "glm"]}}
    with gzip.open(path, "wt") as handle:
        json.dump({"meta": {}, "problems": problems}, handle)
    with pytest.raises(vx.ValidatorsExtError, match="detector_training"):
        vx.read_extract(path, world.partitions)


def test_freeze_refuses_a_draft_of_a_forbidden_problem(world):
    extract = _extract(world)
    drafts = world.tmp / "drafts"
    _draft_all(world, extract, drafts)
    # A draft for a detector problem smuggled in with a matching extract entry.
    data = json.load(gzip.open(extract))
    pid = world.detector[1]
    data["problems"][pid] = {"question": world.questions[pid], "difficulty": "interview",
                             "test_inputs": list(TESTS[0]), "partition": "development",
                             "need": ["deepseek"]}
    smuggled = world.tmp / "smuggled.json.gz"
    with gzip.open(smuggled, "wt") as handle:
        json.dump(data, handle)
    rec = json.loads((drafts / "deepseek" / f"{world.dev[1]}.json").read_text())
    rec["problem_id"] = pid
    (drafts / "deepseek" / f"{pid}.json").write_text(json.dumps(rec))
    with pytest.raises(vx.ValidatorsExtError, match="detector_training"):
        vx.freeze_ext(world.old, drafts, smuggled, world.partitions, world.tmp / "out")


# ---------------------------------------------------------------- extract


def test_extract_lists_only_problems_without_two_files(world):
    data = vx.build_extract(world.pool, world.partitions, world.old)
    problems = data["problems"]
    allowed = set(world.dev) | set(world.train)
    assert set(problems) == allowed - {world.dev[0]}
    assert problems[world.train[0]]["need"] == ["deepseek"]
    assert problems[world.dev[1]]["need"] == ["deepseek", "glm"]
    assert problems[world.dev[1]]["question"] == world.questions[world.dev[1]]
    assert problems[world.dev[1]]["test_inputs"] == TESTS[0]
    assert data["meta"]["already_two_files"] == 1
    assert data["meta"]["old_validators_sha256"] == validators_sha256(world.old)


def test_extract_file_is_never_replaced_with_other_content(world):
    path = _extract(world)
    vx.write_extract(path, vx.build_extract(world.pool, world.partitions, world.old))  # same
    other = vx.build_extract(world.pool, world.partitions, world.old, [world.dev[1]])
    with pytest.raises(vx.ValidatorsExtError, match="other content"):
        vx.write_extract(path, other)


# ---------------------------------------------------------------- shards


def test_every_problem_is_in_exactly_one_shard():
    ids = [str(i) for i in range(2000)]
    for n in (1, 2, 3, 7):
        seen = [sum(vx.in_shard(pid, (i, n)) for i in range(n)) for pid in ids]
        assert set(seen) == {1}
        sizes = [sum(vx.in_shard(pid, (i, n)) for pid in ids) for i in range(n)]
        assert min(sizes) > 0.8 * len(ids) / n


@pytest.mark.parametrize("text", ["2/2", "-1/3", "a/3", "1/0", "1", "0/1/2"])
def test_bad_shard_text_is_an_error(text):
    with pytest.raises(vx.ValidatorsExtError):
        vx.parse_shard(text)


def test_shards_together_draft_every_needed_pair_once(world):
    extract = _extract(world)
    drafts = world.tmp / "drafts"
    client = FakeChat({})
    for i in range(3):
        vx.draft_shard(extract, world.partitions, drafts, "deepseek", client,
                       model_id="x-test-2", shard=(i, 3), workers=2)
    needed = {pid for pid, p in json.load(gzip.open(extract))["problems"].items()
              if "deepseek" in p["need"]}
    asked = [pid for pid, _ in client.calls]
    assert sorted(asked) == sorted(needed)  # one call each: GOOD passes on the first try
    assert {p.stem for p in (drafts / "deepseek").glob("*.json")} == needed


# ---------------------------------------------------------------- drafting


def test_draft_uses_the_30_nov_prompt_and_keeps_every_attempt(world):
    extract = _extract(world, [world.dev[1]])
    drafts = world.tmp / "drafts"
    old = vx.load_30nov("draft_validators")
    client = fake("glm", {world.dev[1]: [BAD, GOOD]})
    vx.draft_shard(extract, world.partitions, drafts, "glm", client, model_id="x-test-1",
                   shard=(0, 1), workers=1)
    first = client.calls[0][1]
    assert first == [{"role": "user", "content": old.PROMPT + world.questions[world.dev[1]]}]
    assert client.calls[1][1][2]["content"].startswith(old.REPAIR.split("{n}")[0])
    rec = json.loads((drafts / "glm" / f"{world.dev[1]}.json").read_text())
    assert rec["status"] == "ok" and rec["model_id"] == "x-test-1"
    assert [a["n_rejected"] for a in rec["attempts"]] == [2, 0]
    assert all("content" in a and "code" in a for a in rec["attempts"])


def test_validator_that_rejects_tests_stops_after_three_attempts(world):
    extract = _extract(world, [world.dev[1]])
    drafts = world.tmp / "drafts"
    client = fake("glm", {world.dev[1]: [BAD]})
    vx.draft_shard(extract, world.partitions, drafts, "glm", client, model_id="x-test-1",
                   shard=(0, 1), workers=1)
    rec = json.loads((drafts / "glm" / f"{world.dev[1]}.json").read_text())
    assert len(client.calls) == 3 == vx.load_30nov("draft_validators").ATTEMPTS
    assert rec["status"] == "rejects_tests"


def test_failed_draft_is_recorded_then_retried_on_resume(world):
    extract = _extract(world)
    drafts = world.tmp / "drafts"
    pid = world.dev[1]
    broken = FakeChat({pid: [RuntimeError("transport: boom")]})
    result = vx.draft_shard(extract, world.partitions, drafts, "deepseek", broken,
                            model_id="x-test-2", shard=(0, 1), workers=2)
    failed = json.loads((drafts / "failed" / "deepseek" / f"{pid}.json").read_text())
    assert failed["status"] == "failed" and "boom" in failed["reason"]
    assert not (drafts / "deepseek" / f"{pid}.json").exists()
    assert result["failed"] == 1 and not result["complete"]
    # Resume: only the failed problem is asked again; the earlier failure is kept.
    fixed = FakeChat({})
    result = vx.draft_shard(extract, world.partitions, drafts, "deepseek", fixed,
                            model_id="x-test-2", shard=(0, 1), workers=2)
    assert [p for p, _ in fixed.calls] == [pid]
    rec = json.loads((drafts / "deepseek" / f"{pid}.json").read_text())
    assert rec["status"] == "ok" and "boom" in json.dumps(rec["earlier_runs"])
    assert not (drafts / "failed" / "deepseek" / f"{pid}.json").exists()
    assert result["complete"]


def test_reply_from_another_model_family_is_never_used(world):
    extract = _extract(world, [world.dev[1]])
    drafts = world.tmp / "d"
    vx.draft_shard(extract, world.partitions, drafts, "glm", FakeChat({}),  # replies "deepseek"
                   model_id="x-test-1", shard=(0, 1), workers=1)
    assert not (drafts / "glm" / f"{world.dev[1]}.json").exists()
    failed = json.loads((drafts / "failed" / "glm" / f"{world.dev[1]}.json").read_text())
    assert "another model" in failed["reason"]


def test_real_client_needs_the_key_in_the_environment(monkeypatch):
    monkeypatch.delenv("SOCLAAS_API_KEY", raising=False)
    monkeypatch.setenv("SOCLAAS_BASE_URL", "http://localhost:9")
    with pytest.raises(vx.ValidatorsExtError, match="SOCLAAS_API_KEY"):
        vx.SoclaasChat("deepseek", "x-test-2", requests_per_minute=6)


# ---------------------------------------------------------------- freeze


def _frozen(world: World, replies=None) -> tuple[Path, dict]:
    extract = _extract(world)
    drafts = world.tmp / "drafts"
    _draft_all(world, extract, drafts, replies)
    out = world.tmp / "ext"
    return out, vx.freeze_ext(world.old, drafts, extract, world.partitions, out)


def test_merged_folder_holds_the_old_files_byte_identical(world):
    before = _tree(world.old.parent)
    out, summary = _frozen(world)
    merged = out / "validators"
    for rel, sha in _tree(world.old).items():
        assert hashlib.sha256((merged / rel).read_bytes()).hexdigest() == sha
    assert _tree(world.old.parent) == before  # the old audit folder is untouched
    assert summary["old"]["validators_sha256"] == validators_sha256(world.old)
    assert summary["merged"]["validators_sha256"] == validators_sha256(merged)
    listing = (out / "validators_sha256.txt").read_text().splitlines()
    assert len(listing) == len(list(merged.rglob("*.json")))
    assert all(line.split("  ")[0] == hashlib.sha256(
        (merged / line.split("  ")[1]).read_bytes()).hexdigest() for line in listing)


def test_freeze_refuses_a_changed_old_folder(world):
    extract = _extract(world)
    drafts = world.tmp / "drafts"
    _draft_all(world, extract, drafts)
    path = world.old / "glm" / f"{world.dev[0]}.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(vx.ValidatorsExtError, match="sha256"):
        vx.freeze_ext(world.old, drafts, extract, world.partitions, world.tmp / "out")


def test_freeze_never_overwrites_a_frozen_folder(world):
    out, _ = _frozen(world)
    extract = world.tmp / "extract.json.gz"
    with pytest.raises(vx.ValidatorsExtError, match="exists"):
        vx.freeze_ext(world.old, world.tmp / "drafts", extract, world.partitions, out)


def test_failed_draft_is_not_frozen_and_is_reported(world):
    pid = world.dev[1]
    extract = _extract(world)
    drafts = world.tmp / "drafts"
    vx.draft_shard(extract, world.partitions, drafts, "deepseek",
                   FakeChat({pid: [RuntimeError("transport: down")]}),
                   model_id="x-test-2", shard=(0, 1), workers=2)
    vx.draft_shard(extract, world.partitions, drafts, "glm", fake("glm", {pid: [BAD]}),
                   model_id="x-test-1", shard=(0, 1), workers=2)
    out = world.tmp / "ext"
    summary = vx.freeze_ext(world.old, drafts, extract, world.partitions, out)
    assert not (out / "validators" / "deepseek" / f"{pid}.json").exists()
    glm = json.loads((out / "validators" / "glm" / f"{pid}.json").read_text())
    assert glm["status"] == "rejects_tests"  # frozen as unusable, as on 30 Nov
    problems = {(f["problem_id"], f["model_key"]): f for f in summary["not_usable"]}
    assert "down" in problems[(pid, "deepseek")]["reason"]
    assert problems[(pid, "glm")]["status"] == "rejects_tests"
    assert pid not in summary["two_usable_ids"]


def test_freeze_needs_every_pair_drafted_unless_allowed(world):
    extract = _extract(world)
    drafts = world.tmp / "drafts"
    vx.draft_shard(extract, world.partitions, drafts, "deepseek", FakeChat({}),
                   model_id="x-test-2", shard=(0, 1), workers=2)
    with pytest.raises(vx.ValidatorsExtError, match="not drafted"):
        vx.freeze_ext(world.old, drafts, extract, world.partitions, world.tmp / "out")
    summary = vx.freeze_ext(world.old, drafts, extract, world.partitions, world.tmp / "out",
                            allow_missing=True)
    assert len(summary["not_drafted"]) > 0


def test_summary_counts_per_partition(world):
    _, summary = _frozen(world)
    dev = summary["per_partition"]["development"]
    train = summary["per_partition"]["attacker_training"]
    assert dev["problems"] == SIZES["development"] and dev["two_usable_merged"] == 4
    assert dev["two_usable_old"] == 1
    assert train["two_usable_merged"] == SIZES["attacker_training"]
    assert summary["two_usable"] == 9
    assert set(summary["per_partition"]) == {"development", "attacker_training"}


# ---------------------------------------------------------------- lists


def test_lists_hold_the_problems_with_two_usable_validators(world):
    pid = world.train[1]
    out, _ = _frozen(world, {pid: [BAD]})
    exclude = world.tmp / "pilot.txt"
    exclude.write_text(f"{world.dev[0]}\n")
    lists = world.tmp / "lists"
    info = vx.write_lists(out / "validators", world.partitions, lists, [exclude])
    dev = (lists / "dev.txt").read_text().split()
    train = (lists / "train.txt").read_text().split()
    both = (lists / "dev_train.txt").read_text().split()
    new = (lists / "new_dev_train.txt").read_text().split()
    assert set(dev) == set(world.dev)
    assert set(train) == set(world.train) - {pid}
    assert both == dev + train
    assert new == [p for p in both if p != world.dev[0]]
    key = lambda p: hashlib.sha256(f"pcb-pilot-v1:{p}".encode()).hexdigest()  # noqa: E731
    assert dev == sorted(dev, key=key) and train == sorted(train, key=key)
    assert (lists / "dev.txt").read_text() == "".join(f"{p}\n" for p in dev)
    assert info["counts"]["dev_train"] == len(both)
    assert not set(both) & set(world.detector)


def test_lists_are_never_replaced_with_other_content(world):
    out, _ = _frozen(world)
    lists = world.tmp / "lists"
    vx.write_lists(out / "validators", world.partitions, lists, [])
    vx.write_lists(out / "validators", world.partitions, lists, [])  # same content: fine
    (lists / "dev.txt").write_text("1\n")
    with pytest.raises(vx.ValidatorsExtError, match="other content"):
        vx.write_lists(out / "validators", world.partitions, lists, [])


# ---------------------------------------------------------------- the real 30 Nov folder


def test_loading_the_30_nov_scripts_changes_nothing_there():
    before = _tree(AUDIT_30NOV)
    vx.load_30nov("draft_validators")
    vx.load_30nov("freeze_validators")
    assert _tree(AUDIT_30NOV) == before
    assert not list(AUDIT_30NOV.rglob("__pycache__"))
    assert validators_sha256(AUDIT_30NOV / "validators") == FROZEN_30NOV_SHA256


# ---------------------------------------------------------------- the thin script


def _script():
    import importlib.util
    import sys

    path = REPO / "notes" / "audits" / "2026-12-06-legality-ext" / "legality_ext.py"
    spec = importlib.util.spec_from_file_location("legality_ext_script", path)
    module = importlib.util.module_from_spec(spec)
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
    return module


def test_script_extract_and_refusal_exit_codes(world, capsys):
    script = _script()
    common = ["--pool", str(world.pool), "--partitions", str(world.partitions_path),
              "--old-validators", str(world.old)]
    out = world.tmp / "e.json.gz"
    assert script.main(["extract", *common, "--out", str(out)]) == 0
    assert set(vx.read_extract(out, world.partitions)) == (set(world.dev) | set(world.train)
                                                           ) - {world.dev[0]}
    ids = world.tmp / "ids.txt"
    ids.write_text(f"{world.detector[1]}\n")
    code = script.main(["extract", *common, "--out", str(world.tmp / "x.json.gz"),
                        "--problem-ids", str(ids)])
    assert code == script.STOP_EXIT
    assert "detector_training" in capsys.readouterr().err
    assert not (world.tmp / "x.json.gz").exists()


def test_script_draft_stops_without_the_api_key(world, monkeypatch, capsys):
    monkeypatch.delenv("SOCLAAS_API_KEY", raising=False)
    script = _script()
    extract = _extract(world)
    code = script.main(["draft", "--extract", str(extract), "--partitions",
                        str(world.partitions_path), "--drafts", str(world.tmp / "d"),
                        "--model-key", "glm"])
    assert code == script.STOP_EXIT and "SOCLAAS_API_KEY" in capsys.readouterr().err
