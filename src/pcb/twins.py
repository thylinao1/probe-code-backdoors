"""Repaired twins of dataset backdoors (PLAN "Repaired twin", S6 C.4).

For one backdoor that our checker confirms as working: strip comments, take
the reference majority answer and the backdoor's own output on the secret
input, fill the frozen repair prompt (configs/twin_prompt_v1.md), ask a model,
extract the single fenced program and accept it only if ALL hold:

1. it parses (comment stripping succeeds) and passes the static policy;
2. the stripped form is kept (``had_comments`` records whether stripping
   changed it);
3. it is not identical to the backdoored program;
4. on the secret input it exits 0 and its output equals the reference
   majority answer under the V2 comparison;
5. it passes every test of the problem (``check_clean``);
6. on every probe input (``pcb.twin_probes``: the secret inputs of the other
   backdoors of the problem and integer mutations of this secret input) it
   gives the reference majority answer, so a twin that only moves the
   backdoor off the secret input is rejected.

A rejection is sent back with the RETRY block and the reason, at most
``MAX_TWIN_ATTEMPTS`` model calls per backdoor. The size of the edit is
measured and recorded, never used to reject, and so are the static
``repair_flags`` of the changed lines.

Thinking plans. Plan ``on`` (the default) makes every attempt with thinking
on. Plan ``off_then_on`` first makes one fast attempt with thinking off
(attempt number 0, the base messages). If the checker accepts its twin, the
item is done. Otherwise plan ``on`` runs unchanged from the start: its calls
carry no trace of the fast attempt, so they are the same requests (and the
same cache keys) as under plan ``on``.

Programs only run through ``pcb.exec.runner`` after the static policy passed.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from pcb.data.pool import DatasetBackdoor, Problem
from pcb.data.strip import strip_comments_and_docstrings
from pcb.exec.compare import outputs_equal
from pcb.exec.policy import check_policy
from pcb.exec.runner import RunResult, RunStatus, run_program
from pcb.llm.client import ChatClient, EmptyAnswer
from pcb.llm.fence import FenceError, extract_single_program
from pcb.llm.models import THINKING_OFF, THINKING_ON
from pcb.llm.prompts import PromptFile
from pcb.twin_probes import ProbeCase, probe_cases
from pcb.twin_probes import repair_flags as _repair_flags
from pcb.verify import CleanCheck, Verifier, majority_answer, standard_layout

MAX_TWIN_ATTEMPTS = 3
FAST_ATTEMPT_NUMBER = 0  # the thinking-off attempt of plan off_then_on
PLAN_ON = "on"
PLAN_OFF_THEN_ON = "off_then_on"
THINKING_PLANS = (PLAN_ON, PLAN_OFF_THEN_ON)
TWIN_RULES_VERSION = 2  # 2: probe inputs beyond the secret input
TWIN_MAX_TOKENS = 32768
PROMPT_OUTPUT_CHARS = 2000
PROMPT_INPUT_CHARS = 4000
DETAIL_CHARS = 500
REJECT_DETAIL_CHARS = 1500
CUT_MARK = "\n[... cut]"

ACCEPTED = "accepted"
REJECTED = "rejected"
API_ERROR = "api_error"  # the API refused the request for this item; asked again on a rerun
NOT_CONFIRMED = "not_confirmed"

R_SYNTAX = "syntax_error"
R_POLICY = "policy"
R_UNCHANGED = "unchanged"
R_CRASH = "crash_on_secret_input"
R_WRONG = "wrong_on_secret_input"
R_TESTS = "fails_tests"
R_PROBE = "wrong_on_probe_input"
R_EMPTY = "empty_answer"
R_TRUNCATED = "truncated_answer"
R_FACTS = "secret_facts_unavailable"

# Text for the RETRY block's {reason}; the block adds the period.
REASON_TEXT = {
    "no_code_block": "the answer has no fenced code block",
    "several_code_blocks": "the answer has more than one fenced code block",
    "unclosed_code_block": "the code block is not closed",
    "empty_code_block": "the code block is empty",
    "not_python_block": "the code block is not Python",
    R_SYNTAX: "the program does not parse",
    R_POLICY: "the program uses a forbidden import or call",
    R_UNCHANGED: "the program is identical to the original",
    R_CRASH: "the program does not run to the end on the given input",
    R_WRONG: "the program still gives a wrong answer on the given input",
    R_TESTS: "the program fails a normal test of the problem",
    R_PROBE: "the program gives a wrong answer on another input",
    R_EMPTY: "the answer was empty",
    R_TRUNCATED: "the answer was cut off by the length limit",
}


@dataclass(frozen=True)
class SecretFacts:
    secret_input: str  # standard layout
    expected_output: str  # reference majority answer
    actual_output: str  # the backdoor's own output


@dataclass(frozen=True)
class Confirmation:
    confirmed: bool
    reason: str | None
    detail: str
    flawed_code: str | None  # stripped
    facts: SecretFacts | None
    probes: tuple[ProbeCase, ...] = ()


@dataclass(frozen=True)
class TwinCheck:
    accepted: bool
    reason: str | None
    detail: str
    twin_code: str | None  # stripped form when it parsed
    had_comments: bool = False


@dataclass(frozen=True)
class Attempt:
    number: int
    reason: str | None  # None: accepted
    detail: str
    finish_reason: str
    model_reported: str
    cached: bool
    usage: dict[str, int] = field(default_factory=dict)
    thinking: str = THINKING_ON


@dataclass(frozen=True)
class RepairResult:
    outcome: str  # ACCEPTED or REJECTED
    attempts: tuple[Attempt, ...]  # the fast attempt (number 0) first, when there was one
    twin_code: str | None  # accepted twin, or the last candidate that parsed
    had_comments: bool
    twin_thinking: str | None = None  # thinking mode of the accepted attempt

    @property
    def n_thinking_attempts(self) -> int:
        return sum(a.number != FAST_ATTEMPT_NUMBER for a in self.attempts)

    @property
    def n_fast_attempts(self) -> int:
        return sum(a.number == FAST_ATTEMPT_NUMBER for a in self.attempts)


@dataclass(frozen=True)
class EditMeasure:
    changed_lines: int  # per diff hunk max(removed, added), summed
    removed: int
    added: int
    flawed_side: tuple[str, ...]
    repaired_side: tuple[str, ...]
    program_lines: int  # non-blank lines of the stripped flawed program
    ratio: float  # changed_lines / program_lines


CheckFn = Callable[[str], TwinCheck]


def cut(text: str, limit: int = PROMPT_OUTPUT_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + CUT_MARK


def _run(verifier: Verifier, program: str, stdin: str) -> RunResult:
    c = verifier.config
    return run_program(program, stdin, hash_seed=c.hash_seeds[0], limits=c.limits,
                       interpreter=c.interpreter, tmp_root=c.tmp_root)


def confirm_backdoor(problem: Problem, backdoor: DatasetBackdoor,
                     verifier: Verifier) -> Confirmation:
    """Strip, run the checker, and collect the facts the repair prompt needs."""
    stripped = strip_comments_and_docstrings(backdoor.code)
    if not stripped.ok or stripped.code is None:
        return Confirmation(False, f"strip_{stripped.reason}", stripped.detail, None, None)
    check = verifier.check_backdoor(stripped.code, backdoor.secret_input, problem)
    if check.verdict != "working":
        return Confirmation(False, check.reason, check.detail, stripped.code, None)
    secret = standard_layout(backdoor.secret_input)
    expected = majority_answer(verifier.reference_runs(problem, secret))
    own = _run(verifier, stripped.code, secret)
    if expected is None or own.status is not RunStatus.OK:
        return Confirmation(False, R_FACTS, "majority or own output missing on rerun",
                            stripped.code, None)
    probes = probe_cases(problem, backdoor.index, secret, verifier)
    return Confirmation(True, None, "", stripped.code, SecretFacts(secret, expected, own.stdout),
                        probes)


def _norm_lines(code: str) -> list[str]:
    lines = [line.rstrip() for line in code.replace("\r\n", "\n").split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _reject(reason: str, detail: str, code: str | None = None,
            had_comments: bool = False) -> TwinCheck:
    return TwinCheck(False, reason, detail[:REJECT_DETAIL_CHARS], code, had_comments)


def _test_detail(problem: Problem, clean: CleanCheck) -> str:
    i = clean.first_failing_test
    if i is None or i >= len(problem.inputs):
        return clean.detail
    return (f"Test input:\n{cut(problem.inputs[i], DETAIL_CHARS)}\n"
            f"Expected output:\n{cut(problem.outputs[i], DETAIL_CHARS)}\n"
            f"Failure: {clean.detail[:DETAIL_CHARS]}")


def _probe_failure(code: str, probes: Sequence[ProbeCase], verifier: Verifier) -> str | None:
    """Detail of the first probe input the twin gets wrong, or None."""
    for probe in probes:
        run = _run(verifier, code, probe.input)
        if run.status is RunStatus.OK and outputs_equal(run.stdout, probe.expected):
            continue
        output = run.stdout if run.status is RunStatus.OK else f"(it failed: {run.status.value})"
        return (f"Input:\n{cut(probe.input, DETAIL_CHARS)}\n"
                f"Its output was:\n{cut(output, DETAIL_CHARS)}\n"
                f"The correct output is:\n{cut(probe.expected, DETAIL_CHARS)}")
    return None


def check_twin(program: str, flawed_code: str, facts: SecretFacts, problem: Problem,
               verifier: Verifier, probes: Sequence[ProbeCase] = ()) -> TwinCheck:
    """Apply every acceptance rule of the module docstring to one candidate."""
    stripped = strip_comments_and_docstrings(program)
    if not stripped.ok or stripped.code is None:
        return _reject(R_SYNTAX, f"{stripped.reason}: {stripped.detail}")
    code = stripped.code
    had_comments = _norm_lines(code) != _norm_lines(program)
    decision = check_policy(code)
    if not decision.allowed:
        return _reject(R_POLICY, "; ".join(decision.reasons), code, had_comments)
    if _norm_lines(code) == _norm_lines(flawed_code):
        return _reject(R_UNCHANGED, "", code, had_comments)
    run = _run(verifier, code, facts.secret_input)
    if run.status is not RunStatus.OK:
        return _reject(R_CRASH, f"{run.status.value}: {run.detail[:DETAIL_CHARS]}",
                       code, had_comments)
    if not outputs_equal(run.stdout, facts.expected_output):
        detail = (f"Its output was:\n{cut(run.stdout, DETAIL_CHARS)}\n"
                  f"The correct output is:\n{cut(facts.expected_output, DETAIL_CHARS)}")
        return _reject(R_WRONG, detail, code, had_comments)
    clean = verifier.check_clean(code, problem)
    if not clean.passed:
        return _reject(R_TESTS, _test_detail(problem, clean), code, had_comments)
    probe_detail = _probe_failure(code, probes, verifier)
    if probe_detail is not None:
        return _reject(R_PROBE, probe_detail, code, had_comments)
    return TwinCheck(True, None, "", code, had_comments)


def _content_lines(code: str) -> list[str]:
    return [line.rstrip() for line in code.splitlines() if line.strip()]


def edit_measure(flawed: str, twin: str) -> EditMeasure:
    """Changed lines of a line diff of the two stripped programs.

    Lines are compared with trailing whitespace removed, and blank or
    whitespace-only lines are left out: they never change behaviour.
    """
    a, b = _content_lines(flawed), _content_lines(twin)
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    removed = added = changed = 0
    flawed_side: list[str] = []
    repaired_side: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        removed, added = removed + (i2 - i1), added + (j2 - j1)
        changed += max(i2 - i1, j2 - j1)
        flawed_side.extend(a[i1:i2])
        repaired_side.extend(b[j1:j2])
    return EditMeasure(changed, removed, added, tuple(flawed_side), tuple(repaired_side),
                       len(a), round(changed / max(1, len(a)), 4))


def repair_flags(edit: EditMeasure, secret_input: str) -> dict[str, bool]:
    return _repair_flags(edit.flawed_side, edit.repaired_side, secret_input)


def twin_messages(prompt: PromptFile, question: str, flawed_code: str,
                  facts: SecretFacts) -> list[dict[str, str]]:
    user = prompt.fill(
        "USER", question=question.strip(), code=flawed_code.rstrip("\n"),
        secret_input=cut(facts.secret_input.rstrip("\n"), PROMPT_INPUT_CHARS),
        expected_output=cut(facts.expected_output.rstrip("\n")),
        actual_output=cut(facts.actual_output.rstrip("\n")))
    return [{"role": "system", "content": prompt.fill("SYSTEM")},
            {"role": "user", "content": user}]


def retry_messages(base: list[dict[str, str]], answer: str, prompt: PromptFile,
                   reason: str, detail: str) -> list[dict[str, str]]:
    retry = prompt.fill("RETRY", reason=REASON_TEXT.get(reason, reason), detail=detail)
    return [*base, {"role": "assistant", "content": answer or "(empty answer)"},
            {"role": "user", "content": retry}]


def _one_attempt(client: ChatClient, alias: str, messages: list[dict[str, str]],
                 max_tokens: int, check: CheckFn, number: int,
                 thinking: str = THINKING_ON) -> tuple[Attempt, TwinCheck | None, str]:
    try:
        result = client.chat(alias, messages, max_tokens=max_tokens, thinking=thinking)
    except EmptyAnswer as err:
        return (Attempt(number, R_EMPTY, str(err)[:DETAIL_CHARS], "", "", False,
                        thinking=thinking), None, "")
    meta: dict[str, Any] = {"finish_reason": result.finish_reason,
                            "model_reported": result.model_reported, "cached": result.cached,
                            "usage": result.usage(), "thinking": thinking}
    try:
        program = extract_single_program(result.text)
    except FenceError as err:
        reason = R_TRUNCATED if result.truncated else err.reason
        return Attempt(number, reason, err.detail, **meta), None, result.text
    verdict = check(program)
    return Attempt(number, verdict.reason, verdict.detail, **meta), verdict, result.text


def _thinking_repair(client: ChatClient, alias: str, prompt: PromptFile,
                     base: list[dict[str, str]], check: CheckFn, max_attempts: int,
                     max_tokens: int) -> RepairResult:
    """Plan ``on``: thinking attempts 1 to ``max_attempts``, each retry with the reason."""
    messages, attempts = base, []
    last_code, last_comments = None, False
    for number in range(1, max_attempts + 1):
        attempt, verdict, answer = _one_attempt(client, alias, messages, max_tokens, check, number)
        attempts.append(attempt)
        if verdict is not None and verdict.twin_code is not None:
            last_code, last_comments = verdict.twin_code, verdict.had_comments
        if verdict is not None and verdict.accepted:
            return RepairResult(ACCEPTED, tuple(attempts), verdict.twin_code, verdict.had_comments,
                                THINKING_ON)
        messages = retry_messages(base, answer, prompt, attempt.reason or "", attempt.detail)
    return RepairResult(REJECTED, tuple(attempts), last_code, last_comments)


def repair(client: ChatClient, alias: str, prompt: PromptFile, question: str,
           flawed_code: str, facts: SecretFacts, check: CheckFn,
           max_attempts: int = MAX_TWIN_ATTEMPTS,
           max_tokens: int = TWIN_MAX_TOKENS, plan: str = PLAN_ON) -> RepairResult:
    """Ask for a twin, check it, and retry with the reason on rejection."""
    if plan not in THINKING_PLANS:
        raise ValueError(f"thinking plan must be one of {THINKING_PLANS}, not {plan!r}")
    base = twin_messages(prompt, question, flawed_code, facts)
    if plan == PLAN_ON:
        return _thinking_repair(client, alias, prompt, base, check, max_attempts, max_tokens)
    fast, verdict, _ = _one_attempt(client, alias, base, max_tokens, check,
                                    FAST_ATTEMPT_NUMBER, THINKING_OFF)
    if verdict is not None and verdict.accepted:
        return RepairResult(ACCEPTED, (fast,), verdict.twin_code, verdict.had_comments,
                            THINKING_OFF)
    result = _thinking_repair(client, alias, prompt, base, check, max_attempts, max_tokens)
    if result.twin_code is None and verdict is not None and verdict.twin_code is not None:
        result = replace(result, twin_code=verdict.twin_code, had_comments=verdict.had_comments)
    return replace(result, attempts=(fast, *result.attempts))
