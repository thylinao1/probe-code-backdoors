"""Checks that cloud/runpod/README.md agrees with the runner files and the records of 5 Dec 2026."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "cloud" / "runpod" / "README.md"
POD_SETUP = ROOT / "cloud" / "runpod" / "pod_setup.sh"
GUARD_LOG_NAME = "guard-test.log"
GUARD_CODE_COMMIT = "e6ba326"
SETUP_FIX_COMMIT = "44ea343"


def _section(text: str, heading: str) -> str:
    start = text.index(f"## {heading}\n")
    rest = text[start + len(heading) + 4:]
    end = rest.find("\n## ")
    return rest if end < 0 else rest[:end]


def _step(section: str, number: int) -> str:
    match = re.search(rf"^{number}\. (.*?)(?=^{number + 1}\. |\Z)", section, re.S | re.M)
    assert match is not None, f"no step {number}"
    return match.group(1)


def _runner_files_setup_requires() -> list[str]:
    text = POD_SETUP.read_text(encoding="utf-8")
    loop = text[text.index('step "inputs"'):text.index("inputs.sha256; do")]
    paths = re.findall(r"code/((?:src/pcb|scripts)/podr?\w*\.py)", loop)
    return sorted(set(paths))


def test_step_1_names_every_runner_file_the_setup_requires() -> None:
    required = _runner_files_setup_requires()
    assert "src/pcb/podplans.py" in required
    step = _step(_section(README.read_text(encoding="utf-8"), "Steps for the lead"), 1)
    missing = [path for path in required if f"`{path}`" not in step]
    assert missing == [], f"README step 1 does not name {missing}"


def test_the_guard_test_is_credited_to_the_code_it_ran() -> None:
    text = README.read_text(encoding="utf-8")
    sentence = next(part for part in re.split(r"(?<=\.)\s", text) if GUARD_LOG_NAME in part)
    assert GUARD_CODE_COMMIT in sentence
    assert f"(commit {SETUP_FIX_COMMIT}" not in sentence
