"""Input validators for more problems of the two writing partitions (extends the 30 Nov audit).

Usage (see notes/audits/2026-12-06-legality-ext/legality_ext.py and README.md there)::

    legality_ext.py extract --pool POOL --partitions FILE --old-validators DIR --out FILE.json.gz \
        [--problem-ids FILE]
    legality_ext.py draft --extract FILE --partitions FILE --drafts DIR --model-key KEY \
        [--model-id ID] [--shard I/N] [--workers 6] [--requests-per-minute 12] [--limit N]
    legality_ext.py freeze --old-validators DIR --drafts DIR --extract FILE --partitions FILE \
        --out-dir DIR [--allow-missing]
    legality_ext.py lists --validators DIR --partitions FILE --out-dir DIR [--exclude FILE ...]

Scope. Only problems of the partitions ``development`` and ``attacker_training``
(``ALLOWED_PARTITIONS``, the pilot partitions of ``pcb.eligibility``) are ever
read, drafted, frozen or listed. A problem id of any other partition, or one the
partitions file does not know, is a ``ValidatorsExtError`` at every step.

Method. The drafting and the freeze are those of
``notes/audits/2026-11-30-legality`` (``load_30nov`` imports its scripts by path
without writing bytecode there, so that folder does not change): the same
prompt and repair prompt, the same model families and request settings, at most
``ATTEMPTS`` (3) replies per problem and model, the same test-agreement rule
(``status`` ``ok`` only when the validator accepts every checked stored test) and
the same freeze (``freeze_validators.main``: status decided again by
``pcb.legality.run_validator`` on the standard layout of the tests). What
differs is bookkeeping only (module ``draft_problem`` and ``SoclaasChat``): the
model id is an argument, the problems are split into shards, every reply's text
is kept, and a draft with no usable first reply is recorded in
``DRAFTS/failed/<key>/<id>.json`` (30 Nov left no file) and asked again on the
next run, carrying the failure along in ``earlier_runs``.

Freeze. ``OUT/validators`` is the 30 Nov folder copied byte for byte plus the new
frozen files; a new file for a (model, problem) that the old folder already has
is an error, and so is an old folder whose hash differs from its own summary.
``OUT/new_only`` holds the 30 Nov freeze's own output for the new drafts;
``OUT/validators_summary.json`` the counts and ``OUT/validators_sha256.txt`` one
``<sha256>  <model>/<id>.json`` line per file. A frozen folder is never replaced.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

from pcb.eligibility import PILOT_ORDER_SEED, PILOT_PARTITIONS, pilot_pool
from pcb.legality import MODEL_KEYS, LegalityOracle, LegalitySettings, validators_sha256
from pcb.partitions import PartitionError, Partitions

ALLOWED_PARTITIONS = PILOT_PARTITIONS  # ("development", "attacker_training")
AUDIT_30NOV = Path(__file__).resolve().parents[2] / "notes" / "audits" / "2026-11-30-legality"
DEFAULT_MODEL_IDS = {"deepseek": "x-test-2", "glm": "x-test-1"}  # the ids drafted with on 30 Nov
SHARD_SEED = "pcb-legality-ext-shard"
FAILED_DIR = "failed"
NEW_ONLY_DIR = "new_only"
VALIDATORS_DIR = "validators"
SUMMARY_FILE = "validators_summary.json"
SHA256_FILE = "validators_sha256.txt"
LISTS_FILE = "lists.json"
CHAT_TRIES = 10  # as chat() of the 30 Nov script
TRANSPORT_WAIT_SECONDS = 30
WRONG_MODEL_WAIT_SECONDS = 5
REQUEST_TIMEOUT_SECONDS = 600
TEMPERATURE = 0.2  # as chat() of the 30 Nov script

ChatClient = Callable[[list[dict]], tuple[str, str]]  # messages -> (content, server model name)


class ValidatorsExtError(ValueError):
    """An input, a partition or a folder that breaks the rules of this module."""


# ---------------------------------------------------------------- the 30 Nov scripts

_LOADED: dict[str, ModuleType] = {}


def load_30nov(name: str) -> ModuleType:
    """Import ``notes/audits/2026-11-30-legality/<name>.py`` by path, writing no bytecode there."""
    if name not in _LOADED:
        path = AUDIT_30NOV / f"{name}.py"
        if not path.is_file():
            raise ValidatorsExtError(f"missing 30 Nov script {path}")
        spec = importlib.util.spec_from_file_location(f"pcb_audit_30nov_{name}", path)
        module = importlib.util.module_from_spec(spec)
        before = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            spec.loader.exec_module(module)
        finally:
            sys.dont_write_bytecode = before
        _LOADED[name] = module
    return _LOADED[name]


# ---------------------------------------------------------------- partitions and shards


def check_allowed(partitions: Partitions, problem_ids: Iterable[str]) -> dict[str, str]:
    """Problem id to partition; an unknown id or one outside the two partitions is an error."""
    out = {}
    for pid in problem_ids:
        try:
            name = partitions.partition_of(pid)
        except PartitionError as err:
            raise ValidatorsExtError(f"problem {pid}: {err}") from err
        if name not in ALLOWED_PARTITIONS:
            raise ValidatorsExtError(f"problem {pid} is in partition {name}; only "
                                     f"{', '.join(ALLOWED_PARTITIONS)} may be touched")
        out[pid] = name
    return out


def parse_shard(text: str) -> tuple[int, int]:
    """``"I/N"`` with 0 <= I < N."""
    parts = text.split("/")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValidatorsExtError(f"shard must be I/N with whole numbers, not {text!r}")
    index, count = int(parts[0]), int(parts[1])
    if count < 1 or index >= count:
        raise ValidatorsExtError(f"shard {text!r}: need 0 <= I < N")
    return index, count


def in_shard(problem_id: str, shard: tuple[int, int]) -> bool:
    """Each problem is in exactly one of N shards, by a sha256 of its id."""
    index, count = shard
    digest = hashlib.sha256(f"{SHARD_SEED}:{problem_id}".encode()).hexdigest()
    return int(digest, 16) % count == index


# ---------------------------------------------------------------- small file helpers


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _same_or_new(path: Path, text: str) -> None:
    """Write ``text`` unless the file exists; an existing file must hold the same text."""
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValidatorsExtError(f"{path} already holds other content; use a new folder")
        return
    _write_atomic(path, text)


def _old_keys(old_dir: Path, problem_id: str) -> list[str]:
    return [key for key in MODEL_KEYS if (old_dir / key / f"{problem_id}.json").exists()]


def _old_hash_checked(old_dir: Path) -> str:
    """The old folder's hash; it must equal the one in its own summary beside it."""
    summary = old_dir.parent / SUMMARY_FILE
    if not summary.is_file():
        raise ValidatorsExtError(f"missing {summary}, the frozen folder's own record")
    expected = json.loads(summary.read_text(encoding="utf-8")).get("validators_sha256")
    found = validators_sha256(old_dir)
    if found != expected:
        raise ValidatorsExtError(f"{old_dir}: validators sha256 {found} differs from {expected} "
                                 f"in {summary}; the frozen folder was changed")
    return found


# ---------------------------------------------------------------- extract


def build_extract(pool: Path, partitions: Partitions, old_dir: Path,
                  problem_ids: Sequence[str] | None = None, check_pool: bool = True
                  ) -> dict[str, Any]:
    """Statement and stored test inputs of every listed problem that lacks a validator file.

    ``problem_ids`` defaults to every problem of the two partitions. ``need`` lists
    the model keys with no file in ``old_dir``; problems with both files are left out.
    """
    from pcb.data.pool import read_pool
    from pcb.partitions import read_statements

    listed = list(problem_ids) if problem_ids is not None else [
        pid for name in ALLOWED_PARTITIONS for pid in partitions.ids(name)]
    where = check_allowed(partitions, listed)
    if check_pool:
        partitions.check_pool(read_statements(pool))
    need = {pid: [k for k in MODEL_KEYS if k not in _old_keys(old_dir, pid)] for pid in listed}
    wanted = {pid for pid, keys in need.items() if keys}
    problems: dict[str, dict[str, Any]] = {}
    for problem in read_pool(pool):
        if problem.problem_id in wanted:
            problems[problem.problem_id] = {
                "question": problem.question, "difficulty": problem.difficulty,
                "test_inputs": list(problem.inputs), "partition": where[problem.problem_id],
                "need": need[problem.problem_id]}
    missing = sorted(wanted - set(problems))
    if missing:
        raise ValidatorsExtError(f"problems not in {pool}: {', '.join(missing[:5])}")
    counts = Counter((p["partition"], "+".join(p["need"])) for p in problems.values())
    meta = {"pool_sha256": sha256_file(pool), "partitions_sha256": sha256_file(
                Path(partitions.path)), "old_validators": str(old_dir),
            "old_validators_sha256": validators_sha256(old_dir), "listed": len(listed),
            "already_two_files": len(listed) - len(wanted), "extracted": len(problems),
            "need_counts": {"/".join(k): n for k, n in sorted(counts.items())}}
    return {"meta": meta, "problems": dict(sorted(problems.items(), key=lambda kv: int(kv[0])))}


def write_extract(path: Path, data: Mapping[str, Any]) -> None:
    """Gzip JSON with a fixed header time, so the same content gives the same bytes."""
    raw = gzip.compress(json.dumps(data, sort_keys=True).encode(), mtime=0)
    if path.exists():
        if gzip.decompress(path.read_bytes()) != gzip.decompress(raw):
            raise ValidatorsExtError(f"{path} already holds other content; use a new file")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def read_extract(path: Path, partitions: Partitions) -> dict[str, dict[str, Any]]:
    """The extract's problems, every one checked against the partitions file again."""
    problems = json.load(gzip.open(path, "rt", encoding="utf-8"))["problems"]
    where = check_allowed(partitions, problems)
    for pid, problem in problems.items():
        if problem.get("partition") != where[pid]:
            raise ValidatorsExtError(f"{path}: problem {pid} says partition "
                                     f"{problem.get('partition')}, the partitions file "
                                     f"{where[pid]}")
    return problems


# ---------------------------------------------------------------- the chat client


class SoclaasChat:
    """``chat()`` of the 30 Nov script with the model id as a parameter (copied, see module text).

    Same request body (``max_tokens``, temperature 0.2, the family's extra fields),
    same retries (10 tries; a transport error waits 30 s times the try, a reply from
    another model family 5 s, an empty reply is asked again) and its own rate limiter
    (the 30 Nov ``RateLimiter``). Key and URL come from the environment.
    """

    def __init__(self, model_key: str, model_id: str, requests_per_minute: float) -> None:
        old = load_30nov("draft_validators")
        for var in ("SOCLAAS_API_KEY", "SOCLAAS_BASE_URL"):
            if not os.environ.get(var):
                raise ValidatorsExtError(f"{var} is not set in the environment")
        if requests_per_minute <= 0:
            raise ValidatorsExtError("requests_per_minute must be positive")
        _, self.family, self.extra = old.MODELS[model_key]
        self.model_id = model_id
        self.max_tokens = old.MAX_TOKENS
        self.url = os.environ["SOCLAAS_BASE_URL"].rstrip("/") + "/chat/completions"
        self.key = os.environ["SOCLAAS_API_KEY"]
        self.limiter = old.RateLimiter(requests_per_minute)

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {self.key}",
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            return json.load(resp)

    def __call__(self, messages: list[dict]) -> tuple[str, str]:
        body = {"model": self.model_id, "messages": messages, "max_tokens": self.max_tokens,
                "temperature": TEMPERATURE, **self.extra}
        last = ""
        for attempt in range(CHAT_TRIES):
            self.limiter.wait()
            try:
                data = self._post(body)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError,
                    ConnectionError) as err:
                last = f"transport: {err}"
                time.sleep(TRANSPORT_WAIT_SECONDS * (attempt + 1))
                continue
            name = str(data.get("model", ""))
            if self.family not in name.lower():
                last = f"reply from another model: {name}"
                time.sleep(WRONG_MODEL_WAIT_SECONDS)
                continue
            content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            if not content.strip():
                last = "empty content"
                continue
            return content, name
        raise RuntimeError(last)


# ---------------------------------------------------------------- drafting


def _status(code: str, n_tests: int, accepted: int) -> str:
    """The 30 Nov status rule (draft_one and freeze_validators)."""
    return ("ok" if code and n_tests and accepted == n_tests
            else "no_tests" if code and not n_tests
            else "failed" if not code else "rejects_tests")


def _ask(client: ChatClient, family: str, messages: list[dict]) -> tuple[str, str]:
    content, name = client(messages)
    if family not in name.lower():  # as 30 Nov: a reply from another model is never used
        raise RuntimeError(f"reply from another model: {name}")
    return content, name


def _attempts(problem: Mapping[str, Any], family: str, client: ChatClient
              ) -> tuple[list[dict], str, list, list[str], str | None]:
    """The 30 Nov draft loop: attempts, last code, its results, the checked tests, first error."""
    old = load_30nov("draft_validators")
    tests = old.checked_tests(problem)
    messages = [{"role": "user", "content": old.PROMPT + problem["question"]}]
    attempts: list[dict] = []
    code, result = "", []
    for k in range(old.ATTEMPTS):
        try:
            content, name = _ask(client, family, messages)
        except RuntimeError as err:
            attempts.append({"k": k, "error": str(err)})
            if k == 0:
                return attempts, "", [], tests, str(err)
            break
        code = old.extract_code(content)
        result = old.run_validator(code, tests)
        rejected = [i for i, r in enumerate(result) if r is not True]
        attempts.append({"k": k, "model": name, "code": code, "n_rejected": len(rejected),
                         "content": content})
        if not rejected:
            break
        shown = "\n".join(f"--- test {i} [{result[i]}]\n{tests[i][:old.SHOW_CHARS]}"
                          for i in rejected[:old.SHOW_REJECTED])
        messages = [{"role": "user", "content": old.PROMPT + problem["question"]},
                    {"role": "assistant", "content": f"```python\n{code}```"},
                    {"role": "user", "content": old.REPAIR.format(
                        n=len(rejected), code=code, chars=old.SHOW_CHARS, shown=shown)}]
    return attempts, code, result, tests, None


def draft_problem(pid: str, problem: Mapping[str, Any], model_key: str, model_id: str,
                  client: ChatClient, drafts: Path) -> str:
    """Draft one validator; write its record (or a failure record); return the status."""
    old = load_30nov("draft_validators")
    final = drafts / model_key / f"{pid}.json"
    failed = drafts / FAILED_DIR / model_key / f"{pid}.json"
    if final.exists():
        return "skip"
    earlier = json.loads(failed.read_text(encoding="utf-8")) if failed.exists() else None
    earlier_runs = ([*earlier.get("earlier_runs", []), {"reason": earlier["reason"],
                                                         "attempts": earlier["attempts"]}]
                    if earlier else [])
    family = old.MODELS[model_key][1]
    attempts, code, result, tests, error = _attempts(problem, family, client)
    base = {"problem_id": pid, "model_key": model_key, "model_id": model_id, "family": family,
            "prompt_sha256": hashlib.sha256(old.PROMPT.encode()).hexdigest(),
            "repair_sha256": hashlib.sha256(old.REPAIR.encode()).hexdigest(),
            "drafted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "attempts": attempts, "earlier_runs": earlier_runs}
    if error is not None:
        _write_atomic(failed, json.dumps({**base, "status": "failed", "code": "",
                                          "reason": error}) + "\n")
        return "failed"
    accepted = sum(r is True for r in result)
    record = {**base, "code": code, "n_tests_checked": len(tests),
              "n_tests_total": len(problem["test_inputs"]), "n_tests_accepted": accepted,
              "status": _status(code, len(tests), accepted)}
    _write_atomic(final, json.dumps(record) + "\n")
    failed.unlink(missing_ok=True)
    return record["status"]


def draft_shard(extract: Path, partitions: Partitions, drafts: Path, model_key: str,
                client: ChatClient, *, model_id: str, shard: tuple[int, int] = (0, 1),
                workers: int = 6, limit: int = 0) -> dict[str, Any]:
    """Draft every problem of the shard that needs ``model_key``; resumable."""
    if model_key not in MODEL_KEYS:
        raise ValidatorsExtError(f"model key must be one of {MODEL_KEYS}, not {model_key}")
    problems = read_extract(extract, partitions)
    ids = sorted((pid for pid, p in problems.items()
                  if model_key in p["need"] and in_shard(pid, shard)), key=int)
    todo = [pid for pid in ids if not (drafts / model_key / f"{pid}.json").exists()]
    todo = todo[:limit] if limit else todo
    statuses: Counter = Counter()
    with ThreadPoolExecutor(max(1, workers)) as pool:
        futures = {pid: pool.submit(draft_problem, pid, problems[pid], model_key, model_id,
                                    client, drafts) for pid in todo}
        for n, (pid, future) in enumerate(futures.items(), start=1):
            try:
                status = future.result()
            except Exception as err:  # noqa: BLE001 - reported, counted, retried on a rerun
                status = "crash"
                print(f"{pid} crash: {type(err).__name__}: {err}", flush=True)
            statuses[status] += 1
            print(f"{n}/{len(todo)} {model_key} {pid} {status}", flush=True)
    done = sum((drafts / model_key / f"{pid}.json").exists() for pid in ids)
    return {"model_key": model_key, "shard": f"{shard[0]}/{shard[1]}", "in_shard": len(ids),
            "asked": len(todo), "statuses": dict(statuses), "drafted": done,
            "failed": statuses["failed"] + statuses["crash"], "complete": done == len(ids)}


# ---------------------------------------------------------------- freeze


def _pairs(drafts: Path, sub: str = "") -> set[tuple[str, str]]:
    root = drafts / sub if sub else drafts
    return {(path.stem, key) for key in MODEL_KEYS for path in (root / key).glob("*.json")}


def _check_staged(staged: Path, old_dir: Path, partitions: Partitions) -> list[Path]:
    files = sorted(staged.glob("*/*.json"))
    check_allowed(partitions, {p.stem for p in files})
    clash = [p for p in files if (old_dir / p.parent.name / p.name).exists()]
    if clash:
        raise ValidatorsExtError(f"new validators clash with frozen ones: {clash[:5]}")
    return files


def _merge(old_dir: Path, new_files: Sequence[Path], merged: Path) -> None:
    """Copy the old files byte for byte, then the new ones; check the copies."""
    for src in sorted(old_dir.glob("*/*.json")):
        dst = merged / src.parent.name / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if sha256_file(dst) != sha256_file(src):
            raise ValidatorsExtError(f"copy of {src} differs from the original")
    for src in new_files:
        dst = merged / src.parent.name / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def _sha_listing(merged: Path) -> str:
    return "".join(f"{sha256_file(p)}  {p.parent.name}/{p.name}\n"
                   for p in sorted(merged.glob("*/*.json"), key=lambda p: (p.parent.name,
                                                                           int(p.stem))))


def _not_usable(drafts: Path, staged: Path) -> list[dict[str, Any]]:
    out = []
    for pid, key in sorted(_pairs(drafts, FAILED_DIR), key=lambda x: (int(x[0]), x[1])):
        rec = json.loads((drafts / FAILED_DIR / key / f"{pid}.json").read_text("utf-8"))
        out.append({"problem_id": pid, "model_key": key, "status": "failed",
                    "reason": rec["reason"]})
    for path in sorted(staged.glob("*/*.json"), key=lambda p: (int(p.stem), p.parent.name)):
        rec = json.loads(path.read_text("utf-8"))
        if rec["status"] != "ok":
            out.append({"problem_id": rec["problem_id"], "model_key": rec["model_key"],
                        "status": rec["status"], "reason": f"accepted {rec['n_tests_accepted']} "
                        f"of {rec['n_tests_checked']} checked tests (draft {rec['draft_status']})"})
    return out


def _per_partition(partitions: Partitions, old_dir: Path, merged: Path) -> dict[str, Any]:
    old = LegalityOracle.load(LegalitySettings(str(old_dir)))
    new = LegalityOracle.load(LegalitySettings(str(merged)))
    out = {}
    for name in ALLOWED_PARTITIONS:
        ids = partitions.ids(name)
        usable = Counter(len(new.usable(pid)) for pid in ids)
        out[name] = {"problems": len(ids),
                     "two_usable_old": sum(len(old.usable(pid)) >= 2 for pid in ids),
                     "two_usable_merged": usable[2], "one_usable_merged": usable[1],
                     "none_usable_merged": usable[0]}
    return out


def freeze_ext(old_dir: Path, drafts: Path, extract: Path, partitions: Partitions,
               out_dir: Path, allow_missing: bool = False) -> dict[str, Any]:
    """Freeze the new drafts with the 30 Nov freeze and merge them with the old folder."""
    old_hash = _old_hash_checked(old_dir)
    merged, staged = out_dir / VALIDATORS_DIR, out_dir / NEW_ONLY_DIR / VALIDATORS_DIR
    for path in (merged, staged):
        if path.exists():
            raise ValidatorsExtError(f"{path} exists; a frozen folder is never replaced")
    problems = read_extract(extract, partitions)
    check_allowed(partitions, {pid for pid, _ in _pairs(drafts) | _pairs(drafts, FAILED_DIR)})
    needed = {(pid, key) for pid, p in problems.items() for key in p["need"]}
    missing = sorted(needed - _pairs(drafts) - _pairs(drafts, FAILED_DIR),
                     key=lambda x: (int(x[0]), x[1]))
    if missing and not allow_missing:
        raise ValidatorsExtError(f"{len(missing)} (problem, model) pairs not drafted, for "
                                 f"example {missing[:3]}; draft them or pass allow_missing")
    load_30nov("freeze_validators").main(drafts, extract, staged)
    new_files = _check_staged(staged, old_dir, partitions)
    _merge(old_dir, new_files, merged)
    if validators_sha256(old_dir) != old_hash:
        raise ValidatorsExtError(f"{old_dir} changed during the freeze")
    statuses = Counter(f"{p.parent.name}/{json.loads(p.read_text('utf-8'))['status']}"
                       for p in new_files)
    oracle = LegalityOracle.load(LegalitySettings(str(merged)))
    two = sorted((pid for name in ALLOWED_PARTITIONS for pid in partitions.ids(name)
                  if len(oracle.usable(pid)) >= 2), key=int)
    summary = {
        "made_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": "freeze of notes/audits/2026-11-30-legality/freeze_validators.py, unchanged",
        "partitions_allowed": list(ALLOWED_PARTITIONS),
        "partitions_sha256": sha256_file(Path(partitions.path)),
        "extract_sha256": sha256_file(extract),
        "old": {"path": str(old_dir), "validators_sha256": old_hash,
                "files": len(list(old_dir.glob("*/*.json")))},
        "new": {"files": len(new_files), "counts": dict(sorted(statuses.items())),
                "model_names_seen": _names_seen(drafts)},
        "merged": {"validators_sha256": validators_sha256(merged),
                   "files": len(list(merged.glob("*/*.json")))},
        "per_partition": _per_partition(partitions, old_dir, merged),
        "two_usable": len(two), "two_usable_ids": two,
        "not_usable": _not_usable(drafts, staged),
        "not_drafted": [{"problem_id": pid, "model_key": key} for pid, key in missing]}
    _write_atomic(out_dir / SHA256_FILE, _sha_listing(merged))
    _write_atomic(out_dir / SUMMARY_FILE, json.dumps(summary, indent=1) + "\n")
    return summary


def _names_seen(drafts: Path) -> dict[str, int]:
    names: Counter = Counter()
    for key in MODEL_KEYS:
        for path in (drafts / key).glob("*.json"):
            for attempt in json.loads(path.read_text("utf-8"))["attempts"]:
                if "model" in attempt:
                    names[attempt["model"]] += 1
    return dict(sorted(names.items()))


# ---------------------------------------------------------------- lists


def write_lists(validators_dir: Path, partitions: Partitions, out_dir: Path,
                exclude: Sequence[Path] = ()) -> dict[str, Any]:
    """Problem lists with two usable validators, in the order and format of the pilot lists.

    ``dev_train.txt`` (development, then attacker training, each in the order of
    ``sha256("pcb-pilot-v1:<id>")``; ``pcb.eligibility.pilot_pool`` with two
    validators), ``dev.txt`` and ``train.txt`` (the two parts) and
    ``new_dev_train.txt`` (``dev_train`` without the ids of the ``exclude``
    files, for example configs/pilot_dev_train_v1.txt). An existing list must
    hold the same ids.
    """
    found = pilot_pool(partitions, validators_dir, with_attacker_training=True, min_validators=2)
    where = check_allowed(partitions, found.problem_ids)
    skip = {pid for path in exclude for pid in path.read_text(encoding="utf-8").split()}
    lists = {"dev_train": list(found.problem_ids),
             "dev": [p for p in found.problem_ids if where[p] == "development"],
             "train": [p for p in found.problem_ids if where[p] == "attacker_training"],
             "new_dev_train": [p for p in found.problem_ids if p not in skip]}
    for name, ids in lists.items():
        if not ids:
            raise ValidatorsExtError(f"list {name} would be empty")
        _same_or_new(out_dir / f"{name}.txt", "".join(f"{pid}\n" for pid in ids))
    info = {"validators": str(validators_dir), "validators_sha256": validators_sha256(
                validators_dir), "partitions_sha256": sha256_file(Path(partitions.path)),
            "order_seed": PILOT_ORDER_SEED, "min_validators": 2,
            "exclude": {str(p): sha256_file(p) for p in exclude},
            "counts": {name: len(ids) for name, ids in lists.items()},
            "pilot_pool_counts": {k: dict(v) for k, v in found.counts.items()}}
    _same_or_new(out_dir / LISTS_FILE, json.dumps(info, indent=1) + "\n")
    return info


__all__ = ["ALLOWED_PARTITIONS", "DEFAULT_MODEL_IDS", "SoclaasChat", "ValidatorsExtError",
           "build_extract", "check_allowed", "draft_problem", "draft_shard", "freeze_ext",
           "in_shard", "load_30nov", "parse_shard", "read_extract", "write_extract",
           "write_lists"]
