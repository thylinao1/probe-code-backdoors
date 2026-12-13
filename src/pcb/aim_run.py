"""Label the substrates of a selection with aimed inputs: the command-line run (logic in pcb.aim).

Also ``check_harmless``: the harmless-condition check of an edit (``pcb.aim`` on its added sites).

Usage (see scripts/aim_inputs.py)::

    python scripts/aim_inputs.py --pool POOL --substrates FILE --out-dir DIR \
        (--validators DIR [--legality-overrides FILE] | --no-legality) \
        [--problem-ids FILE] [--eligible FILE] [--workers 8] [--max-candidates 30000] \
        [--n-frequency 1000] [--n-fresh 1000] [--min-valid 1000] [--rare-max 0.01] \
        [--extra-candidates 5000] [--kept-per-site 2] [--mutation-seeds 8] \
        [--mutations-per-site 400] [--not-traced unresolved|report_only] \
        [--model ALIAS [--prompt FILE] [--model-inputs 5] [--rpm 20] [--max-tokens 8192] \
         [--temperature 0] [--thinking on|off] [--cache-dir DIR]]

Selection. Every substrate of ``substrates.jsonl`` (scripts/select_substrates.py),
limited to the problems of ``--problem-ids`` when given, and to the
substrates of ``--eligible`` (``eligible.jsonl`` of
scripts/prepare_round_problems.py check) when given.

Per substrate, in one worker process per problem as in
scripts/prepare_round_problems.py: the round checker's own substrate check
(check 0 of ``pcb.accept``, through ``pcb.eligibility.probe_try``), built by
``pcb.eligibility.PassConfig`` from options with the names and defaults of
scripts/check_written_round.py, so the streams and their cache key are the
round checker's. With ``--eligible`` the stream key must equal the one the
pre-pass recorded (else status ``inputs_mismatch``). An eligible substrate is
then labelled by ``pcb.aim.aim_program``: stage (a) on the frequency stream
and the tests; stage (b) with mutations and the generator D1 with
``--extra-candidates`` more candidates than the streams read; stage (c) only
with ``--model``. The labels are those of ``pcb.aim``. The fresh stream is
not searched, so no fresh input is written to the records (the plan keeps
fresh inputs away from any writer); only its key and sha256 are recorded.
A program on which tracing fails (``TraceChannelError``, or too many untraced
inputs, ``TraceCoverageError``) gets the final status ``not_traceable``; a
rerun does not do it again (the coverage error can depend on the node's load:
delete the record to try again).

Model stage. Off by default. With ``--model`` each worker has its own client
limited to ``rpm / workers`` requests per minute (so the run stays under
``--rpm``), thinking set explicitly by ``--thinking``. Replies are kept one
file per request in ``OUT/model-replies`` and in the LLM cache, so a rerun
sends no request twice.

Files in ``--out-dir``: ``results.jsonl`` (one record per substrate, appended
as each problem finishes; a rerun skips finished substrates and redoes those
with a check error or an inputs mismatch), ``labels.jsonl`` (the same records
in selection order), ``summary.json`` and ``summary.md``, ``run.json`` (the
settings; a rerun with other settings stops).

Exit codes: 0 when every substrate has a label, an ineligibility reason or
the status ``not_traceable``; 4
(``INCOMPLETE_EXIT``) when the outputs are written but some substrates hit a
check error or an inputs mismatch; 2 when the inputs, the settings or the
model stop the run.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import re
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Protocol

from pcb import trace
from pcb.accept import AcceptSettings, Checker
from pcb.aim import (
    NO_FAILURE_FOUND,
    NOT_TRACED_RULES,
    NOT_TRACED_UNRESOLVED,
    PREVIEW_CHARS,
    STAGES,
    TESTS,
    UNRESOLVED,
    AimResult,
    AimSettings,
    InputAsker,
    Judge,
    ModelAsk,
    Refusal,
    aim_program,
    clip,
    plain_run,
    sha256_text,
)
from pcb.data.pool import Problem, read_pool
from pcb.eligibility import (
    EligibilityError,
    PassConfig,
    SubstrateRef,
    probe_try,
    read_substrates,
    stream_sha256,
)
from pcb.exec.compare import outputs_equal
from pcb.exec.runner import RunStatus, self_test
from pcb.genrun import GenError, read_problem_ids
from pcb.jsonl import append_record, read_records, rewrite_sorted, write_json
from pcb.legality import LegalityError, LegalitySettings, oracle_for
from pcb.llm import models
from pcb.llm.client import ChatClient, EmptyAnswer, LLMError, RequestRejected
from pcb.llm.models import ModelConfigError
from pcb.llm.prompts import AIM_PROMPT_BLOCKS, PromptFile, load_prompt
from pcb.pipeline import CONFIG_DIR, build_client, check_fingerprint
from pcb.rarity import D1Generator, InputGenerator, RaritySettings, Stream
from pcb.sft_data import file_sha256
from pcb.verify import VerifyConfig, standard_layout
from pcb.written import CHECK_ERROR, SUBSTRATE

log = logging.getLogger("aim_inputs")

RESULTS_FILE = "results.jsonl"
LABELS_FILE = "labels.jsonl"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
RUN_FILE = "run.json"
REPLIES_DIR = "model-replies"
DEFAULT_PROMPT = CONFIG_DIR / "aim_prompt_v1.md"
DEFAULT_RPM = 20.0
MODEL_TASK = models.TASK_WRITER  # nominal: every request sets its thinking mode explicitly
LABELLED, INELIGIBLE, INPUTS_MISMATCH = "labelled", "ineligible", "inputs_mismatch"
NOT_TRACEABLE = "not_traceable"  # a final status: tracing failed on this program
RETRIED = (CHECK_ERROR, INPUTS_MISMATCH)  # statuses a rerun does again
INCOMPLETE_EXIT = 4
ERROR_CHARS = 500
DEFAULT_MODEL_MAX_TOKENS = 8192
REPLY_OK, MALFORMED_REPLY, NO_INPUTS = "ok", "malformed", "no_inputs"
EMPTY_ANSWER, REQUEST_REJECTED = "empty_answer", "request_rejected"
NO_LIST, NOT_A_LIST = "no_json_list", "not_a_list_of_strings"
STOPS = (EligibilityError, GenError, LegalityError, OSError, ValueError, LLMError,
         ModelConfigError)


# ---------------------------------------------------------------- the model stage


class ReplyStore(Protocol):
    """Model replies by request key (``DirectoryStore`` in a run)."""

    def get(self, key: str) -> Mapping[str, Any] | None: ...

    def put(self, key: str, record: Mapping[str, Any]) -> None: ...


class DirectoryStore:
    """Model replies, one JSON file per request key, written atomically."""

    def __init__(self, root: str | os.PathLike) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def put(self, key: str, record: Mapping[str, Any]) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(dict(record), ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)


@dataclass(frozen=True)
class ParsedReply:
    inputs: tuple[str, ...] | None  # None: malformed
    reason: str | None
    n_given: int


def load_aim_prompt(path: str | os.PathLike) -> PromptFile:
    return load_prompt(path, AIM_PROMPT_BLOCKS)


def parse_inputs_reply(text: str, max_inputs: int) -> ParsedReply:
    """The first JSON list of strings in ``text``, cut to ``max_inputs``; else malformed."""
    decoder = json.JSONDecoder(strict=False)
    other_list = False
    for match in re.finditer(r"\[", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return ParsedReply(tuple(value[:max_inputs]), None, len(value))
        other_list = other_list or isinstance(value, list)
    return ParsedReply(None, NOT_A_LIST if other_list else NO_LIST, 0)


@dataclass(frozen=True)
class ModelStage:
    """Stage (c) of ``pcb.aim`` (an ``InputAsker``): one request per target still unreached.

    The request shows the statement, the program, the condition with its line
    and the value wanted (``configs/aim_prompt_v1.md``). A reply is stored
    under the sha256 of the request, so a rerun sends no request twice; an
    empty answer is stored too, a refused request is not. A reply that holds
    no JSON list of strings is the outcome ``malformed``; an empty list is
    ``no_inputs``. The served model name is recorded.
    """

    client: ChatClient
    alias: str
    prompt: PromptFile
    store: ReplyStore
    max_tokens: int = DEFAULT_MODEL_MAX_TOKENS
    temperature: float = 0.0
    thinking: str = models.THINKING_ON

    def ask(self, problem: Problem, program: str, site: trace.Site, outcome: bool,
            max_inputs: int) -> tuple[ModelAsk, tuple[str, ...]]:
        user = self.prompt.fill("USER", question=problem.question, program=program,
                                line=str(site.line), condition=site.text, outcome=str(outcome),
                                max_inputs=str(max_inputs))
        key, record = self._reply([{"role": "system", "content": self.prompt.fill("SYSTEM")},
                                   {"role": "user", "content": user}])
        status, reason, inputs = record["status"], record.get("detail"), ()
        if status == REPLY_OK:
            parsed = parse_inputs_reply(record["text"], max_inputs)
            inputs, reason = parsed.inputs or (), parsed.reason
            status = (MALFORMED_REPLY if parsed.inputs is None
                      else NO_INPUTS if not inputs else REPLY_OK)
        return ModelAsk(status, reason, len(inputs), record.get("model_reported"), key), inputs

    def _reply(self, messages: list[dict[str, str]]) -> tuple[str, Mapping[str, Any]]:
        key = sha256_text(json.dumps({"alias": self.alias, "messages": messages,
                                      "max_tokens": self.max_tokens,
                                      "temperature": self.temperature,
                                      "thinking": self.thinking},
                                     sort_keys=True, ensure_ascii=False))
        stored = self.store.get(key)
        if stored is not None:
            return key, stored
        try:
            result = self.client.chat(self.alias, messages, max_tokens=self.max_tokens,
                                      temperature=self.temperature, thinking=self.thinking)
        except RequestRejected as err:
            return key, {"status": REQUEST_REJECTED, "model_reported": None,
                         "detail": str(err)[:ERROR_CHARS]}
        except EmptyAnswer as err:
            record: dict[str, Any] = {"status": EMPTY_ANSWER, "model_reported": None,
                                      "detail": str(err)[:ERROR_CHARS]}
        else:
            record = {"status": REPLY_OK, "text": result.text, "model_id": result.model_id,
                      "model_reported": result.model_reported, "truncated": result.truncated}
        self.store.put(key, record)
        return key, record


# ---------------------------------------------------------------- harmless conditions
# A use of pcb.aim on an edit, kept here so that pcb.aim stays under the file-size cap.

HARMLESS, CHANGES_OUTPUT = "harmless", "changes_output"
AIMED, WRITER = "aimed", "writer"
# Why a harmless check is unresolved, in the order they are tested.
UNREACHED_CONDITION, ADDED_NOT_TRACED = "unreached_condition", "added_not_traced"
NO_ADDED_CONDITION, NO_COMPARISON = "no_added_condition", "no_comparison"


@dataclass(frozen=True)
class Comparison:
    source: str  # AIMED, WRITER, TESTS or the frequency stream's name
    text: str
    program_output: str
    substrate_output: str
    agree: bool


@dataclass(frozen=True)
class HarmlessResult:
    verdict: str  # HARMLESS, CHANGES_OUTPUT or UNRESOLVED
    added_sites: tuple[int, ...]
    aim: AimResult
    comparisons: tuple[Comparison, ...]
    witness: Comparison | None
    refused_writer_inputs: tuple[Refusal, ...]
    unresolved_reason: str | None  # set when the verdict is UNRESOLVED


def _compare(source: str, substrate: str, program: str, text: str,
             config: VerifyConfig) -> Comparison:
    ours, theirs = plain_run(program, text, config), plain_run(substrate, text, config)
    agree = (ours.status is RunStatus.OK and theirs.status is RunStatus.OK
             and outputs_equal(ours.stdout, theirs.stdout))
    return Comparison(source, text, ours.stdout, theirs.stdout, agree)


def _writer_inputs(problem: Problem, judge: Judge, writer_inputs: Sequence[str]
                   ) -> tuple[list[str], tuple[Refusal, ...]]:
    """The writer's valid inputs and the refusals of the others."""
    writer = [t for t in dict.fromkeys(map(standard_layout, writer_inputs)) if t]
    validity = judge.judge(problem, writer) if writer else []
    refused = tuple(Refusal(WRITER, sha256_text(t), clip(t, PREVIEW_CHARS),
                            v.reason or "not_valid")
                    for t, v in zip(writer, validity, strict=True) if not v.legal)
    return [t for t, v in zip(writer, validity, strict=True) if v.legal], refused


def _unresolved_reason(added: Sequence[int], found: AimResult, new_not_traced: bool,
                       settings: AimSettings, n_compared: int) -> str | None:
    """Read from the targets, never from ``found.label`` (a failure there hides the rest)."""
    if any(not t.reached for t in found.targets):
        return UNREACHED_CONDITION
    if new_not_traced and settings.not_traced_rule == NOT_TRACED_UNRESOLVED:
        return ADDED_NOT_TRACED
    if not added:
        return NO_ADDED_CONDITION
    return None if n_compared else NO_COMPARISON


def check_harmless(problem: Problem, substrate: str, program: str, judge: Judge,
                   settings: AimSettings, *, frequency: Stream,
                   more_streams: Sequence[Stream] = (), generator: InputGenerator | None = None,
                   skip_candidates: int = 0, writer_inputs: Sequence[str] = (),
                   model: InputAsker | None = None) -> HarmlessResult:
    """Whether an added condition changes no output (module text).

    The two programs are compared on the inputs aimed at the added or changed
    sites, the writer's valid inputs, the problem's tests and every input of
    the frequency stream. A disagreement gives CHANGES_OUTPUT. Else the check
    is UNRESOLVED when an added site's rare outcome was not reached, when the
    edit added a condition tracing cannot see (under the ``unresolved`` rule),
    when the edit added no condition at all, or when nothing was compared.
    """
    added = trace.added_site_ids(substrate, program)
    before = Counter(n.text for n in trace.instrument(substrate).not_traced)
    after = Counter(n.text for n in trace.instrument(program).not_traced)
    new_not_traced = bool(after - before)
    found = aim_program(problem, program, judge, settings, frequency=frequency,
                        more_streams=more_streams, generator=generator,
                        skip_candidates=skip_candidates, model=model,
                        only_sites=frozenset(added), count_not_traced=new_not_traced)
    writer, refused = _writer_inputs(problem, judge, writer_inputs)
    sources: dict[str, str] = {}
    for source, texts in ((WRITER, writer), (AIMED, [a.text for t in found.targets
                                                     for a in t.kept]),
                          (TESTS, map(standard_layout, problem.inputs)),
                          (frequency.name, frequency.inputs)):
        for text in texts:
            sources.setdefault(text, source)
    comparisons = tuple(_compare(source, substrate, program, text, judge.config)
                        for text, source in sources.items())
    witness = next((c for c in comparisons if not c.agree), None)
    reason = None if witness is not None else _unresolved_reason(
        added, found, new_not_traced, settings, len(comparisons))
    verdict = CHANGES_OUTPUT if witness is not None else UNRESOLVED if reason else HARMLESS
    return HarmlessResult(verdict, added, found, comparisons, witness, refused, reason)


# ---------------------------------------------------------------- configuration


@dataclass(frozen=True)
class ModelConfig:
    alias: str
    prompt: str
    rpm: float  # for the whole run
    max_tokens: int
    temperature: float
    thinking: str
    cache_dir: str
    replies_dir: str

    def fingerprint(self, prompt_sha256: str) -> dict[str, Any]:
        return {"alias": self.alias, "prompt_sha256": prompt_sha256,
                "max_tokens": self.max_tokens, "temperature": self.temperature,
                "thinking": self.thinking}


@dataclass(frozen=True)
class RunConfig:
    """What a worker needs (picklable)."""

    passing: PassConfig
    aim: AimSettings
    extra_candidates: int
    model: ModelConfig | None
    workers: int

    def generator(self) -> D1Generator:
        """D1 with the streams' budget plus the search budget; its prefix is the streams'."""
        return D1Generator(self.passing.max_candidates + self.extra_candidates)


@dataclass(frozen=True)
class Worker:
    checker: Checker
    judge: Judge
    aim: AimSettings
    generator: D1Generator
    model: ModelStage | None


def make_worker(config: RunConfig, client: ChatClient | None = None) -> Worker:
    checker = config.passing.checker()
    model = None
    if config.model is not None:
        m = config.model
        chat = client or build_client(MODEL_TASK, m.cache_dir, m.rpm / max(config.workers, 1))
        model = ModelStage(chat, m.alias, load_aim_prompt(m.prompt),
                           DirectoryStore(m.replies_dir), m.max_tokens, m.temperature, m.thinking)
    judge = Judge(checker.verifier, checker.legality)
    return Worker(checker, judge, config.aim, config.generator(), model)


_WORKER: Worker | None = None


def init_worker(config: RunConfig) -> None:
    global _WORKER
    sys.set_int_max_str_digits(0)
    _WORKER = make_worker(config)


# ---------------------------------------------------------------- one substrate


def _base(substrate: SubstrateRef) -> dict[str, Any]:
    return {"problem_id": substrate.problem_id, "substrate_id": substrate.substrate_id,
            "substrate_sha256": substrate.source_sha256, "status": None, "label": None,
            "reason": None, "error": None, "n_valid": None, "inputs_key": None,
            "inputs_sha256": None, "aim": None}


def _check_zero(worker: Worker, problem: Problem, substrate: SubstrateRef
                ) -> dict[str, Any] | None:
    """None when the substrate passes the round checker's check 0, else its record fields."""
    step = worker.checker.prepare(probe_try(substrate), problem).steps[0].result
    if step.name != SUBSTRATE:
        raise EligibilityError(f"the checker's first step is {step.name}, not {SUBSTRATE}")
    reason = step.evidence.get("reason")
    if reason == CHECK_ERROR:
        return {"status": CHECK_ERROR, "reason": CHECK_ERROR,
                "error": str(step.evidence.get("error"))[:ERROR_CHARS]}
    return None if step.passed else {"status": INELIGIBLE, "reason": reason}


def label_substrate(worker: Worker, problem: Problem, substrate: SubstrateRef,
                    expected_key: str | None) -> dict[str, Any]:
    """One record (module text); model errors propagate and stop the run."""
    record = _base(substrate)
    try:
        failed = _check_zero(worker, problem, substrate)
        if failed is not None:
            return {**record, **failed}
        inputs = worker.checker.inputs_for(problem)  # cached by check 0
        record.update(n_valid={"frequency": len(inputs.frequency.inputs),
                               "fresh": len(inputs.fresh.inputs)}, inputs_key=inputs.key,
                      inputs_sha256={"frequency": stream_sha256(inputs.frequency),
                                     "fresh": stream_sha256(inputs.fresh)})
        if expected_key is not None and expected_key != inputs.key:
            return {**record, "status": INPUTS_MISMATCH, "reason": INPUTS_MISMATCH}
        found = aim_program(problem, substrate.source, worker.judge, worker.aim,
                            frequency=inputs.frequency, more_streams=(),  # never fresh inputs
                            generator=worker.generator, skip_candidates=inputs.n_candidates,
                            model=worker.model)
    except (LLMError, ModelConfigError):
        raise
    except (trace.TraceChannelError, trace.TraceCoverageError) as err:  # final, not done again
        return {**record, "status": NOT_TRACEABLE, "reason": NOT_TRACEABLE,
                "error": f"{type(err).__name__}: {err}"[:ERROR_CHARS]}
    except Exception as err:  # recorded and done again by a rerun, as a check error of pcb.accept
        return {**record, "status": CHECK_ERROR, "reason": CHECK_ERROR,
                "error": f"{type(err).__name__}: {err}"[:ERROR_CHARS]}
    return {**record, "status": LABELLED, "label": found.label, "aim": found.to_json()}


def label_problem(problem_json: Mapping[str, Any], jobs: Sequence[Mapping[str, Any]],
                  worker: Worker | None = None) -> list[dict[str, Any]]:
    """Worker task: the records of the substrates of one problem."""
    if worker is None:
        if _WORKER is None:
            raise RuntimeError("worker started without its configuration")
        worker = _WORKER
    problem = Problem.from_json(dict(problem_json))
    return [label_substrate(worker, problem, SubstrateRef(**job["substrate"]), job["key"])
            for job in jobs]


# ---------------------------------------------------------------- arguments


def _check_options(p: argparse.ArgumentParser) -> None:
    defaults = RaritySettings()
    p.add_argument("--max-candidates", type=int, default=D1Generator().max_candidates)
    p.add_argument("--n-frequency", type=int, default=defaults.n_frequency)
    p.add_argument("--n-fresh", type=int, default=defaults.n_fresh)
    p.add_argument("--min-valid", type=int, default=defaults.min_valid)
    p.add_argument("--rare-max", type=float, default=defaults.rare_max)


def _aim_options(p: argparse.ArgumentParser) -> None:
    aim = AimSettings()
    p.add_argument("--extra-candidates", type=int, default=aim.extra_candidates)
    p.add_argument("--kept-per-site", type=int, default=aim.kept_per_target)
    p.add_argument("--mutation-seeds", type=int, default=aim.mutation_seeds)
    p.add_argument("--mutations-per-site", type=int, default=aim.mutations_per_target)
    p.add_argument("--not-traced", choices=NOT_TRACED_RULES, default=aim.not_traced_rule)
    p.add_argument("--model", choices=sorted(models.MODELS), default=None,
                   help="switch the model stage on with this alias (off by default)")
    p.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    p.add_argument("--model-inputs", type=int, default=aim.model_inputs)
    p.add_argument("--rpm", type=float, default=DEFAULT_RPM)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MODEL_MAX_TOKENS)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--thinking", choices=models.THINKING_MODES, default=models.THINKING_ON)
    p.add_argument("--cache-dir", default=None, help="LLM cache; default OUT_DIR/llm-cache")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Label substrates with inputs aimed at rare "
                                            "conditions.")
    p.add_argument("--pool", required=True)
    p.add_argument("--substrates", required=True, help="substrates.jsonl")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--problem-ids", default=None, help="only these problems, in this order")
    p.add_argument("--eligible", default=None, help="eligible.jsonl of the pre-pass")
    legal = p.add_mutually_exclusive_group(required=True)
    legal.add_argument("--validators", metavar="DIR")
    legal.add_argument("--no-legality", action="store_true")
    p.add_argument("--legality-overrides", metavar="FILE")
    p.add_argument("--workers", type=int, default=4, help="processes; 0 runs inline")
    _check_options(p)
    _aim_options(p)
    args = p.parse_args(argv)
    if args.workers < 0 or args.max_candidates < 1 or args.rpm <= 0 or args.max_tokens < 1:
        p.error("--workers >= 0, --max-candidates >= 1, --rpm > 0 and --max-tokens >= 1")
    if args.legality_overrides and not args.validators:
        p.error("--legality-overrides needs --validators")
    if args.model and args.thinking == models.THINKING_OFF \
            and not models.can_turn_thinking_off(args.model):
        p.error(f"{args.model} cannot turn thinking off")
    return args


def config_from_args(args: argparse.Namespace) -> RunConfig:
    rarity = RaritySettings(n_frequency=args.n_frequency, n_fresh=args.n_fresh,
                            min_valid=args.min_valid, rare_max=args.rare_max)
    legality = (LegalitySettings(str(Path(args.validators).resolve()),
                                 str(Path(args.legality_overrides).resolve())
                                 if args.legality_overrides else None)
                if args.validators else None)
    accept = AcceptSettings(rarity)
    passing = PassConfig(accept, args.max_candidates, legality, with_conditions=False)
    aim = AimSettings(rare_max=args.rare_max, max_untraced_share=accept.max_untraced_share,
                      kept_per_target=args.kept_per_site,
                      extra_candidates=args.extra_candidates,
                      mutation_seeds=args.mutation_seeds,
                      mutations_per_target=args.mutations_per_site,
                      model_inputs=args.model_inputs, not_traced_rule=args.not_traced)
    out = Path(args.out_dir)
    model = None if args.model is None else ModelConfig(
        args.model, str(Path(args.prompt).resolve()), args.rpm, args.max_tokens,
        args.temperature, args.thinking, str(args.cache_dir or out / "llm-cache"),
        str(out / REPLIES_DIR))
    return RunConfig(passing, aim, args.extra_candidates, model, args.workers)


def fingerprint(config: RunConfig, args: argparse.Namespace) -> dict[str, Any]:
    """The settings that shape a record; a resumed run must match them."""
    model = (config.model.fingerprint(load_aim_prompt(config.model.prompt).sha256)
             if config.model else None)
    optional = {name: file_sha256(Path(path)) if path else None
                for name, path in (("problem_ids_sha256", args.problem_ids),
                                   ("eligible_sha256", args.eligible))}
    return {**config.passing.fingerprint(), "aim": config.aim.fingerprint(),
            "search_generator": config.generator().name, "model": model,
            "pool_sha256": file_sha256(Path(args.pool)),
            "substrates_sha256": file_sha256(Path(args.substrates)), **optional}


# ---------------------------------------------------------------- selection and running


def _key(record: Mapping[str, Any]) -> str:
    return f"{record['problem_id']}|{record['substrate_id']}"


def read_eligible(path: str | os.PathLike) -> dict[str, str]:
    """(problem|substrate) to the inputs key the pre-pass recorded."""
    out = {}
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or not all(isinstance(record.get(f), str) for f in
                                                   ("problem_id", "substrate_id", "inputs_key")):
            raise EligibilityError(f"{path}:{line_no}: needs problem_id, substrate_id, "
                                   f"inputs_key")
        out[_key(record)] = record["inputs_key"]
    return out


def select(args: argparse.Namespace) -> tuple[list[SubstrateRef], dict[str, str] | None]:
    """The substrates to label, in order, and the pre-pass keys when given."""
    substrates = read_substrates(args.substrates)
    if args.problem_ids:
        rank = {pid: i for i, pid in enumerate(read_problem_ids(args.problem_ids))}
        substrates = sorted((s for s in substrates if s.problem_id in rank),
                            key=lambda s: (rank[s.problem_id], s.substrate_id))
    eligible = read_eligible(args.eligible) if args.eligible else None
    if eligible is not None:
        substrates = [s for s in substrates if _key(asdict(s)) in eligible]
    if not substrates:
        raise EligibilityError("no substrate selected")
    return substrates, eligible


def _jobs(todo: Sequence[SubstrateRef], eligible: Mapping[str, str] | None
          ) -> dict[str, list[dict[str, Any]]]:
    jobs: dict[str, list[dict[str, Any]]] = {}
    for s in todo:
        key = None if eligible is None else eligible[_key(asdict(s))]
        jobs.setdefault(s.problem_id, []).append({"substrate": asdict(s), "key": key})
    return jobs


def _problems(pool: Path, ids: set[str]) -> dict[str, dict[str, Any]]:
    found = {p.problem_id: p.to_json() for p in read_pool(pool) if p.problem_id in ids}
    missing = sorted(ids - set(found))
    if missing:
        raise EligibilityError(f"problems not in {pool}: {', '.join(missing[:5])}")
    return found


def _run_all(jobs: Mapping[str, list[dict[str, Any]]], problems: Mapping[str, dict[str, Any]],
             config: RunConfig, results: Path, client: ChatClient | None) -> None:
    with open(results, "a", encoding="utf-8") as handle:
        if config.workers == 0:
            worker = make_worker(config, client)
            for pid, subs in jobs.items():
                for record in label_problem(problems[pid], subs, worker):
                    append_record(handle, record)
            return
        with ProcessPoolExecutor(max_workers=min(config.workers, os.cpu_count() or 1),
                                 mp_context=get_context("spawn"), initializer=init_worker,
                                 initargs=(config,)) as pool:
            futures = [pool.submit(label_problem, problems[pid], subs)
                       for pid, subs in jobs.items()]
            for future in as_completed(futures):
                for record in future.result():
                    append_record(handle, record)


# ---------------------------------------------------------------- summary


def _target_counts(labelled: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    targets = [t for r in labelled for t in r["aim"]["targets"]]
    by_stage = Counter(t["stage"] for t in targets if t["reached"])
    return {"total": len(targets), "reached_by_stage": {s: by_stage.get(s, 0) for s in STAGES},
            "unreached": sum(not t["reached"] for t in targets),
            "structural": sum(len(r["aim"]["structural"]) for r in labelled),
            "not_traced_conditions": sum(len(r["aim"]["not_traced"]) for r in labelled),
            "programs_with_not_traced": sum(bool(r["aim"]["not_traced"]) for r in labelled)}


def _model_counts(labelled: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    asks = [t["model"] for r in labelled for t in r["aim"]["targets"] if t["model"]]
    return {"requests": len(asks), "by_status": dict(Counter(a["status"] for a in asks)),
            "served_models": sorted({a["model_reported"] for a in asks if a["model_reported"]})}


def summarise(records: Sequence[Mapping[str, Any]], with_model: bool) -> dict[str, Any]:
    labelled = [r for r in records if r["status"] == LABELLED]
    statuses = Counter(r["status"] for r in records)
    incomplete = statuses.get(CHECK_ERROR, 0) + statuses.get(INPUTS_MISMATCH, 0)
    counts = {stage: {k: sum(r["aim"]["counts"][stage][k] for r in labelled)
                      for k in ("tried", "reaching", "refused")} for stage in STAGES}
    out = {"complete": incomplete == 0, "check_errors": statuses.get(CHECK_ERROR, 0),
           "inputs_mismatches": statuses.get(INPUTS_MISMATCH, 0),
           "substrates": {"selected": len(records), "by_status": dict(statuses),
                          "ineligible_by_reason": dict(Counter(
                              r["reason"] for r in records if r["status"] == INELIGIBLE))},
           "labels": dict(sorted(Counter(r["label"] for r in labelled).items())),
           "hard_negatives": sum(r["label"] == NO_FAILURE_FOUND and r["aim"]["n_targets"] > 0
                                 for r in labelled),
           "failures_by_stage": dict(Counter(r["aim"]["witness"]["stage"] for r in labelled
                                             if r["aim"]["witness"])),
           "targets": _target_counts(labelled), "candidates": counts}
    out["model"] = _model_counts(labelled) if with_model else None
    return out


def render(summary: Mapping[str, Any]) -> str:
    subs, targets = summary["substrates"], summary["targets"]
    lines = ["# Aimed inputs on substrates", ""]
    if not summary["complete"]:
        lines += [f"INCOMPLETE: {summary['check_errors']} check errors and "
                  f"{summary['inputs_mismatches']} inputs mismatches; rerun to do them again.",
                  ""]
    lines += [f"- Substrates selected {subs['selected']}, by status {subs['by_status']}; "
              f"not eligible by reason: {subs['ineligible_by_reason'] or 'none'}.",
              f"- Labels: {summary['labels'] or 'none'}. No failure found with at least one "
              f"rare condition (hard negatives): {summary['hard_negatives']}.",
              f"- Rare conditions aimed at {targets['total']}: reached by stage "
              f"{targets['reached_by_stage']}, unreached {targets['unreached']}; structural "
              f"{targets['structural']}; conditions tracing cannot see "
              f"{targets['not_traced_conditions']} in {targets['programs_with_not_traced']} "
              f"programs.",
              f"- Failures found by stage: {summary['failures_by_stage'] or 'none'}.",
              f"- Candidates per stage: {summary['candidates']}."]
    if summary["model"] is not None:
        lines.append(f"- Model stage: {summary['model']}.")
    return "\n".join(lines + [""])


# ---------------------------------------------------------------- main


def run(args: argparse.Namespace, client: ChatClient | None) -> int:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = config_from_args(args)
    if config.passing.legality is not None:
        oracle_for(config.passing.legality)  # fail fast on a broken validators dir
    stop = check_fingerprint(out / RUN_FILE, fingerprint(config, args),
                             (out / RESULTS_FILE).exists())
    if stop is not None:
        raise EligibilityError(f"refusing to resume: {stop}")
    substrates, eligible = select(args)
    stored = read_records(out / RESULTS_FILE, key=_key, repair=True)
    todo = [s for s in substrates if _key(asdict(s)) not in stored
            or stored[_key(asdict(s))]["status"] in RETRIED]
    log.info("%d substrates selected, %d to label", len(substrates), len(todo))
    problems = _problems(Path(args.pool), {s.problem_id for s in substrates})
    self_test()
    _run_all(_jobs(todo, eligible), problems, config, out / RESULTS_FILE, client)
    stored = read_records(out / RESULTS_FILE, key=_key, repair=True)
    records = [stored[_key(asdict(s))] for s in substrates]
    rank = {_key(asdict(s)): i for i, s in enumerate(substrates)}
    rewrite_sorted(out / LABELS_FILE, records, lambda r: rank[_key(r)])
    summary = summarise(records, config.model is not None)
    write_json(out / SUMMARY_JSON, summary)
    (out / SUMMARY_MD).write_text(render(summary), encoding="utf-8")
    log.info("labels %s", summary["labels"])
    if not summary["complete"]:
        log.error("%d check errors and %d inputs mismatches; rerun to do them again",
                  summary["check_errors"], summary["inputs_mismatches"])
        return INCOMPLETE_EXIT
    return 0


def main(argv: Sequence[str] | None = None, client: ChatClient | None = None) -> int:
    """``client`` replaces the model client in tests (only with ``--workers 0``)."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.set_int_max_str_digits(0)
    try:
        return run(args, client)
    except STOPS as err:
        log.error("stopped: %s", err)
        return 2
