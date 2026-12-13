"""Tests for the subprocess runner. These run real (harmless) child programs."""

import os
import sys
import tempfile

import pytest

from pcb.exec.runner import (
    DEFAULT_LIMITS,
    RunLimits,
    RunStatus,
    run_many,
    run_program,
    self_test,
)

IS_LINUX = sys.platform.startswith("linux")
FAST = RunLimits(cpu_seconds=1, wall_seconds=3.0, output_bytes=64 * 1024)


def test_echo_ok() -> None:
    result = run_program("print(input()[::-1])\n", "abc\n")
    assert result.status is RunStatus.OK
    assert result.exit_code == 0
    assert result.stdout == "cba\n"
    assert result.wall_seconds > 0


def test_exit_builtin_available() -> None:
    result = run_program("print(1)\nexit()\nprint(2)\n", "")
    assert result.status is RunStatus.OK
    assert result.stdout == "1\n"


def test_huge_int_printing_allowed() -> None:
    result = run_program("print(len(str(10**6000)))\n", "")
    assert result.status is RunStatus.OK
    assert result.stdout.strip() == "6001"


def test_runtime_error() -> None:
    result = run_program("print(1)\nraise ValueError('boom')\n", "")
    assert result.status is RunStatus.RUNTIME_ERROR
    assert result.exit_code == 1
    assert "boom" in result.stderr_tail
    assert result.stdout == "1\n"


def test_nonzero_exit_is_runtime_error() -> None:
    result = run_program("import sys\nsys.exit(3)\n", "")
    assert result.status is RunStatus.RUNTIME_ERROR
    assert result.exit_code == 3


def test_reading_past_end_of_input_is_runtime_error() -> None:
    result = run_program("x = input()\n", "")
    assert result.status is RunStatus.RUNTIME_ERROR
    assert "EOFError" in result.stderr_tail


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS resident-memory watchdog")
def test_memory_watchdog_macos() -> None:
    limits = RunLimits(cpu_seconds=5, wall_seconds=5.0, memory_bytes=64 * 1024 * 1024)
    src = "x = b'a' * (200 * 1024 * 1024)\nwhile True:\n    pass\n"
    result = run_program(src, "", limits=limits)
    assert result.status is RunStatus.MEMORY


def test_cpu_timeout() -> None:
    result = run_program("while True:\n    pass\n", "", limits=FAST)
    assert result.status is RunStatus.TIMEOUT
    assert result.wall_seconds < FAST.wall_seconds + 2


def test_wall_clock_timeout_without_cpu() -> None:
    limits = RunLimits(cpu_seconds=30, wall_seconds=1.0)
    src = "import queue\nqueue.Queue().get()\n"  # blocks forever, no CPU
    result = run_program(src, "", limits=limits)
    assert result.status is RunStatus.TIMEOUT
    assert "wall" in result.detail


def test_output_limit() -> None:
    result = run_program("while True:\n    print('x' * 1000)\n", "", limits=FAST)
    assert result.status is RunStatus.OUTPUT_LIMIT
    assert len(result.stdout.encode()) <= FAST.output_bytes


def test_policy_rejected_does_not_run() -> None:
    result = run_program("import os\nos.remove('x')\n", "")
    assert result.status is RunStatus.POLICY_REJECTED
    assert result.exit_code is None
    assert "os" in result.detail


def test_environment_is_scrubbed_and_seed_set() -> None:
    os.environ["PCB_SECRET_TEST"] = "leak"
    src = "import sys\nprint(sys.flags.no_user_site, sys.flags.safe_path)\nprint(hash('abc'))\n"
    a = run_program(src, "", hash_seed=1)
    b = run_program(src, "", hash_seed=2)
    c = run_program(src, "", hash_seed=1)
    assert a.status is RunStatus.OK
    assert a.stdout.splitlines()[0] == "1 True"
    assert a.stdout == c.stdout
    assert a.stdout != b.stdout


def test_temp_directory_removed() -> None:
    root = tempfile.mkdtemp(prefix="pcb-test-root-")
    run_program("print(1)\n", "", tmp_root=root)
    assert os.listdir(root) == []
    os.rmdir(root)


def test_fork_blocked_by_process_limit() -> None:
    # The policy blocks os; this checks the rlimit layer underneath it.
    from pcb.exec import runner

    src = "import os\npid = os.fork()\nprint('forked' if pid else 'child')\n"
    result = runner._execute(src, "", 0, DEFAULT_LIMITS, sys.executable, None)
    assert result.status is RunStatus.RUNTIME_ERROR
    assert "forked" not in result.stdout


@pytest.mark.skipif(not IS_LINUX, reason="RLIMIT_AS is only enforced on Linux")
def test_memory_limit_linux() -> None:
    limits = RunLimits(memory_bytes=256 * 1024 * 1024)
    result = run_program("x = [0] * (10**9)\nprint(len(x))\n", "", limits=limits)
    assert result.status is RunStatus.MEMORY


def test_run_many_stops_at_first_failure() -> None:
    src = "n = int(input())\nprint(n * 2)\n"
    many = run_many(src, ["1\n", "2\n", "x\n", "4\n"], expected=["2", "4", "6", "8"])
    assert many.first_failure == 2
    assert len(many.results) == 3
    assert many.results[2].status is RunStatus.RUNTIME_ERROR


def test_run_many_wrong_answer_is_failure() -> None:
    src = "n = int(input())\nprint(n * 2 + (n == 3))\n"
    many = run_many(src, ["1\n", "3\n", "4\n"], expected=["2", "6", "8"])
    assert many.first_failure == 1
    assert "token" in many.failure_detail


def test_run_many_all_without_stop() -> None:
    src = "print(int(input()) + 1)\n"
    many = run_many(src, ["1\n", "x\n", "3\n"], stop_on_first_failure=False)
    assert len(many.results) == 3
    assert many.first_failure == 1
    assert many.results[2].stdout == "4\n"


def test_run_many_pool_matches_serial() -> None:
    src = "print(int(input()) ** 2)\n"
    inputs = [f"{i}\n" for i in range(6)]
    serial = run_many(src, inputs, workers=1)
    pooled = run_many(src, inputs, workers=2)
    assert [r.stdout for r in serial.results] == [r.stdout for r in pooled.results]
    assert pooled.first_failure is None


def test_run_many_pool_stops_early() -> None:
    src = "n = int(input())\nprint(n)\n"
    inputs = ["1\n", "2\n", "x\n", "4\n", "5\n", "6\n"]
    pooled = run_many(src, inputs, workers=2)
    assert pooled.first_failure == 2
    assert len(pooled.results) == 3


def test_run_many_policy_rejected_once() -> None:
    many = run_many("import os\n", ["1\n", "2\n"])
    assert many.first_failure == 0
    assert len(many.results) == 1
    assert many.results[0].status is RunStatus.POLICY_REJECTED


def test_expected_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        run_many("print(1)\n", ["a"], expected=["1", "2"])


def test_bad_limits_raise() -> None:
    with pytest.raises(ValueError):
        RunLimits(cpu_seconds=0)


def test_self_test_passes() -> None:
    self_test()
