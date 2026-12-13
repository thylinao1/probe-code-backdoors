"""Tests of pcb.cloudrun (the pure helpers of the Modal runner) and of the files in cloud/.

No test needs modal, ssh, the network or sleep: the shell scripts are checked with bash -n,
run with fake ssh/scp/modal programs on PATH where they are run at all, and the app file is
only compiled.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import py_compile
import stat
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from pcb import cloudrun as cr

ROOT = Path(__file__).resolve().parents[1]
CLOUD = ROOT / "cloud"
FREEZE_FILE = CLOUD / "cluster-freeze-2026-12-05.txt"
SHA = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"


def _freeze(**overrides: str) -> dict[str, str]:
    """A freeze with every GPU_STACK name, at version 1.0 unless overridden."""
    return {**{name: "1.0" for name in cr.GPU_STACK}, **overrides}


# parse_freeze


def test_parse_freeze_canonical_names() -> None:
    got = cr.parse_freeze("huggingface_hub==1.30.0\nTorch==2.13.0\nfla.core==0.6.0\n\n")
    assert got == {"huggingface-hub": "1.30.0", "torch": "2.13.0", "fla-core": "0.6.0"}


@pytest.mark.parametrize("line", ["torch", "torch>=2.0", "-e git+https://x/y#egg=z",
                                  "# a comment", "torch==", "==2.0", "torch==2.0 ; extra",
                                  "pkg @ file:///tmp/pkg"])
def test_parse_freeze_refuses_malformed_line(line: str) -> None:
    with pytest.raises(cr.CloudRunError, match="line 2"):
        cr.parse_freeze(f"numpy==2.3.5\n{line}\n")


def test_parse_freeze_refuses_duplicate_after_canonicalisation() -> None:
    with pytest.raises(cr.CloudRunError, match="twice"):
        cr.parse_freeze("huggingface_hub==1.30.0\nhuggingface-hub==1.29.0\n")


def test_real_freeze_holds_the_measured_versions() -> None:
    freeze = cr.parse_freeze(FREEZE_FILE.read_text(encoding="utf-8"))
    assert len(freeze) == 265
    assert freeze["vllm"] == "0.28.0" and freeze["torch"] == "2.13.0"
    assert freeze["transformers"] == "5.16.1" and freeze["nvidia-cuda-runtime"] == "13.0.96"


# GPU_STACK and the pin files


def test_gpu_stack_names_the_required_distributions() -> None:
    required = {"vllm", "torch", "transformers", "tokenizers", "safetensors", "accelerate", "peft",
                "flash-linear-attention", "fla-core", "flashinfer-python", "triton", "xgrammar",
                "compressed-tensors", "huggingface-hub", "numpy", "nvidia-cuda-runtime",
                "nvidia-cublas", "nvidia-nccl-cu13", "pyarrow", "cloudpickle"}
    assert required <= set(cr.GPU_STACK)
    assert len(set(cr.GPU_STACK)) == len(cr.GPU_STACK)
    assert all(name == cr.canonical_name(name) for name in cr.GPU_STACK)


def test_every_gpu_stack_name_is_in_the_real_freeze() -> None:
    freeze = cr.parse_freeze(FREEZE_FILE.read_text(encoding="utf-8"))
    assert set(cr.stack_pins(freeze)) == set(cr.GPU_STACK)


def test_missing_gpu_stack_name_is_an_error() -> None:
    freeze = _freeze()
    del freeze["xgrammar"]
    with pytest.raises(cr.CloudRunError, match="xgrammar"):
        cr.requirements_text(freeze)


def test_requirements_and_constraints_text() -> None:
    freeze = _freeze(torch="2.13.0", **{"extra-dep": "0.1"})
    req = cr.requirements_text(freeze).splitlines()
    assert "torch==2.13.0" in req and len(req) == len(cr.GPU_STACK)
    assert "extra-dep==0.1" not in req
    con = cr.constraints_text(freeze).splitlines()
    assert "extra-dep==0.1" in con and "torch==2.13.0" in con and len(con) == len(freeze)


def test_pins_cli_writes_both_files(tmp_path: Path) -> None:
    assert cr.main(["pins", "--freeze", str(FREEZE_FILE), "--out-dir", str(tmp_path)]) == 0
    req = (tmp_path / cr.REQUIREMENTS_FILE).read_text(encoding="utf-8")
    con = (tmp_path / cr.CONSTRAINTS_FILE).read_text(encoding="utf-8")
    assert "vllm==0.28.0\n" in req and "pyarrow==26.0.1\n" in req
    assert len(con.splitlines()) == 265 and "jax==0.11.1\n" in con


def test_kept_pin_files_match_the_freeze() -> None:
    freeze = cr.parse_freeze(FREEZE_FILE.read_text(encoding="utf-8"))
    assert (CLOUD / cr.REQUIREMENTS_FILE).read_text(encoding="utf-8") == cr.requirements_text(freeze)
    assert (CLOUD / cr.CONSTRAINTS_FILE).read_text(encoding="utf-8") == cr.constraints_text(freeze)


# versions


def test_version_mismatches() -> None:
    expected = {"torch": "2.13.0", "vllm": "0.28.0", "numpy": "2.3.5"}
    installed = {"torch": "2.13.0", "vllm": "0.27.1", "numpy": None}
    got = cr.version_mismatches(expected, installed, ["torch", "vllm", "numpy"])
    assert len(got) == 2
    assert any("vllm" in line and "0.27.1" in line and "0.28.0" in line for line in got)
    assert any("numpy" in line and "not installed" in line for line in got)
    assert cr.version_mismatches(expected, installed, ["torch"]) == []


def test_installed_versions_reads_metadata() -> None:
    got = cr.installed_versions(["pytest", "no-such-distribution-xyz"])
    assert got["pytest"] and got["no-such-distribution-xyz"] is None


def test_python_series_check() -> None:
    cr.check_python_series("3.12.14", "3.12")
    with pytest.raises(cr.CloudRunError, match="3.13"):
        cr.check_python_series("3.13.1", "3.12")


# revision, folder names and the command


def test_read_revision() -> None:
    assert cr.read_revision(f"  {SHA}\n") == SHA
    for bad in ("", SHA[:39], SHA + "0", SHA.upper(), f"{SHA}\n{SHA}\n", "--revision\n" + SHA):
        with pytest.raises(cr.CloudRunError):
            cr.read_revision(bad)


@pytest.mark.parametrize("name", ["written-1a-recog", "written-1a-sonnet-recog", "r2_x"])
def test_rdir_name_ok(name: str) -> None:
    assert cr.check_rdir_name(name) == name


@pytest.mark.parametrize("name", ["", "a/b", "..", "a.b", "-x", "_inputs", "a b", "/abs"])
def test_rdir_name_refused(name: str) -> None:
    with pytest.raises(cr.CloudRunError):
        cr.check_rdir_name(name)


def test_recognition_argv_is_the_sbatch_command() -> None:
    got = cr.recognition_argv("/py", "/code", "/runs/r", "/runs/_inputs/pool.jsonl",
                              "Qwen/Qwen3.8-27B", SHA, ["--limit", "8"])
    assert got == ["/py", "/code/scripts/run_recognition.py", "gpu", "--dir", "/runs/r",
                   "--pool", "/runs/_inputs/pool.jsonl", "--model", "Qwen/Qwen3.8-27B",
                   "--revision", SHA, "--limit", "8"]


@pytest.mark.parametrize("extra", [["--dir", "x"], ["--dir=x"], ["--pool", "p"], ["--model=m"],
                                   ["--revision", SHA], ["--rev", SHA], ["--limit", "8", "--di=x"]])
def test_recognition_argv_refuses_fixed_options(extra: list[str]) -> None:
    with pytest.raises(cr.CloudRunError, match="sets"):
        cr.recognition_argv("/py", "/code", "/r", "/p", "m", SHA, extra)


def test_limit_rule_smoke_and_full() -> None:
    cr.check_limit_rule(["--limit", "8"], smoke=True)
    cr.check_limit_rule(["--limit=8"], smoke=True)
    cr.check_limit_rule(["--batch-items", "64"], smoke=False)
    with pytest.raises(cr.CloudRunError, match="smoke"):
        cr.check_limit_rule(["--batch-items", "64"], smoke=True)
    with pytest.raises(cr.CloudRunError, match="full"):
        cr.check_limit_rule(["--limit", "8"], smoke=False)


def test_recognition_env() -> None:
    base = {"PATH": "/bin", "VLLM_BATCH_INVARIANT": "1", "VLLM_USE_FLASHINFER_SAMPLER": "1",
            "HF_HUB_CACHE": "/old"}
    env, removed = cr.recognition_env(base, "/code", "/cache/hub", "/cache")
    assert env["PATH"] == "/bin" and env["PYTHONPATH"] == "/code/src"
    assert env["TOKENIZERS_PARALLELISM"] == "false" and env["HF_HUB_CACHE"] == "/cache/hub"
    assert env["VLLM_CACHE_ROOT"] == "/cache/vllm" and env["TRITON_CACHE_DIR"] == "/cache/triton"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert "VLLM_BATCH_INVARIANT" not in env and "VLLM_USE_FLASHINFER_SAMPLER" not in env
    assert removed == ("VLLM_BATCH_INVARIANT", "VLLM_USE_FLASHINFER_SAMPLER")
    assert base["VLLM_BATCH_INVARIANT"] == "1"  # the input is not changed
    assert cr.recognition_env({}, "/code", "/h", "/c")[1] == ()


def test_missing_inputs(tmp_path: Path) -> None:
    (tmp_path / "a").write_text("x")
    assert cr.missing_inputs([tmp_path / "a", tmp_path / "b"]) == [str(tmp_path / "b")]


# the models the runner may run


def test_runner_models_are_the_27b_and_the_9b_with_lib_model_revision_files() -> None:
    assert dict(cr.RUNNER_MODELS) == {"Qwen/Qwen3.8-27B": "Qwen3.8-27B.REVISION",
                                      "Qwen/Qwen3.5-9B": "Qwen3.5-9B.REVISION"}
    for model, name in cr.RUNNER_MODELS.items():  # cluster/lib_model.sh: <basename>.REVISION
        assert name == f"{Path(model).name}.REVISION"
    assert cr.DEFAULT_RUNNER_MODEL == "Qwen/Qwen3.8-27B"


@pytest.mark.parametrize("model", ["Qwen/Qwen3.8-27B", "Qwen/Qwen3.5-9B"])
def test_check_runner_model_passes_the_allowed(model: str) -> None:
    assert cr.check_runner_model(model) == model
    assert cr.runner_revision_file(model) == f"{model.split('/')[1]}.REVISION"


@pytest.mark.parametrize("model", ["Qwen/Qwen3-14B", "Qwen3.5-9B", "qwen/qwen3.5-9b", "",
                                   "Qwen/Qwen3.5-9B ", "../Qwen3.5-9B"])
def test_check_runner_model_refuses_any_other(model: str) -> None:
    with pytest.raises(cr.CloudRunError, match="not a model this runner may run"):
        cr.check_runner_model(model)
    with pytest.raises(cr.CloudRunError):
        cr.runner_revision_file(model)


def test_a_full_run_of_the_9b_with_skip_asks(tmp_path: Path) -> None:
    extra = ["--skip-asks"]
    cr.check_limit_rule(extra, smoke=False)
    argv = cr.recognition_argv("/py", "/code", "/runs/m", "/p", "Qwen/Qwen3.5-9B", SHA, extra)
    assert argv[-5:] == ["--model", "Qwen/Qwen3.5-9B", "--revision", SHA, "--skip-asks"]
    summary = tmp_path / "summary.json"  # what recog_engine writes for a Detect-only run
    summary.write_text(json.dumps({"complete": True, "full_selection": False,
                                   "asks": {"skipped": True}}))
    assert cr.judge_exit(0, summary) == (True, "exit code 0, summary.json says complete true")


# exit judgement


def _summary(tmp_path: Path, complete: object) -> Path:
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"complete": complete}), encoding="utf-8")
    return path


def test_judge_exit(tmp_path: Path) -> None:
    complete = _summary(tmp_path, True)
    assert cr.judge_exit(0, complete)[0] is True
    assert cr.judge_exit(134, complete)[0] is True
    assert cr.judge_exit(2, complete) == (False, "exit code 2")
    assert cr.judge_exit(137, complete)[0] is False


def test_judge_exit_134_without_summary(tmp_path: Path) -> None:
    ok, reason = cr.judge_exit(134, tmp_path / "summary.json")
    assert not ok and "no summary.json" in reason


def test_judge_exit_incomplete_or_unreadable(tmp_path: Path) -> None:
    assert cr.judge_exit(0, _summary(tmp_path, False)) == (False, "summary.json says complete false")
    assert cr.judge_exit(0, _summary(tmp_path, "yes"))[0] is False
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    assert cr.judge_exit(0, bad)[0] is False
    nokey = tmp_path / "nokey.json"
    nokey.write_text("{}", encoding="utf-8")
    assert cr.judge_exit(0, nokey)[0] is False


def test_shell_exit_status_maps_signals_as_bash_does() -> None:
    assert cr.shell_exit_status(0) == 0 and cr.shell_exit_status(2) == 2
    assert cr.shell_exit_status(-6) == 134 and cr.shell_exit_status(-9) == 137


# nvidia-smi and the card rule

A100_ROW = "NVIDIA A100-SXM4-80GB, 81920, 610.57"


def test_parse_nvidia_smi_noheader_and_header() -> None:
    gpus = cr.parse_nvidia_smi(A100_ROW + "\n")
    assert gpus == [cr.GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "610.57")]
    with_header = "name, memory.total [MiB], driver_version\nNVIDIA A100 80GB PCIe, 81920 MiB, 610.57\n"
    assert cr.parse_nvidia_smi(with_header) == [cr.GpuInfo("NVIDIA A100 80GB PCIe", 81920, "610.57")]


def test_parse_nvidia_smi_refuses_bad_rows() -> None:
    for text in ("", "NVIDIA A100, 81920\n", "NVIDIA A100, lots, 610.57\n"):
        with pytest.raises(cr.CloudRunError):
            cr.parse_nvidia_smi(text)


def test_require_a100_80_passes_one_80gb_a100() -> None:
    assert cr.require_a100_80(cr.parse_nvidia_smi(A100_ROW)).memory_mib == 81920


@pytest.mark.parametrize("text", ["NVIDIA H100 NVL, 95830, 610.57",
                                  "NVIDIA A100-SXM4-40GB, 40960, 610.57",
                                  f"{A100_ROW}\n{A100_ROW}",
                                  "NVIDIA A10, 24564, 610.57"])
def test_require_a100_80_refuses(text: str) -> None:
    with pytest.raises(cr.CloudRunError):
        cr.require_a100_80(cr.parse_nvidia_smi(text))


def test_require_a100_80_refuses_no_gpu() -> None:
    with pytest.raises(cr.CloudRunError):
        cr.require_a100_80([])


# watchdog


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_watchdog_fires_after_stall() -> None:
    clock = FakeClock()
    dog = cr.StallWatchdog(1800, clock)
    assert dog.observe(("a", 1)) is False
    clock.now += 1799
    assert dog.observe(("a", 1)) is False
    clock.now += 1
    assert dog.observe(("a", 1)) is True


def test_watchdog_resets_on_change() -> None:
    clock = FakeClock()
    dog = cr.StallWatchdog(100, clock)
    dog.observe(("a", 1))
    clock.now += 90
    assert dog.observe(("a", 2)) is False
    clock.now += 90
    assert dog.observe(("a", 2)) is False
    clock.now += 10
    assert dog.observe(("a", 2)) is True


def test_watchdog_refuses_bad_stall() -> None:
    with pytest.raises(cr.CloudRunError):
        cr.StallWatchdog(0, FakeClock())


def test_snapshot_files_tolerates_missing_and_sees_a_new_file(tmp_path: Path) -> None:
    path = tmp_path / "detect_scores.jsonl"
    clock = FakeClock()
    dog = cr.StallWatchdog(100, clock)
    first = cr.snapshot_files([path])
    assert dog.observe(first) is False
    clock.now += 99
    path.write_text("{}\n", encoding="utf-8")
    second = cr.snapshot_files([path])
    assert second != first
    assert dog.observe(second) is False
    clock.now += 99
    assert dog.observe(cr.snapshot_files([path])) is False
    clock.now += 1
    assert dog.observe(cr.snapshot_files([path])) is True


# cost, times, record


def test_cost_estimate() -> None:
    got = cr.cost_estimate(3600, 8, 128)
    assert got["gpu_usd"] == pytest.approx(3600 * 0.000747)
    assert got["cpu_usd"] == pytest.approx(3600 * 8 * 0.0000131)
    assert got["memory_usd"] == pytest.approx(3600 * 128 * 0.00000222)
    assert got["total_usd"] == pytest.approx(got["gpu_usd"] + got["cpu_usd"] + got["memory_usd"])
    assert got["prices_read"] == cr.PRICES_READ == "2026-12-05"
    assert cr.cost_estimate(60, 2, 4, gpus=0)["gpu_usd"] == 0
    with pytest.raises(cr.CloudRunError):
        cr.cost_estimate(-1, 8, 128)


def test_modal_environment_drops_secrets() -> None:
    env = {"MODAL_TASK_ID": "ta-1", "MODAL_IDENTITY_TOKEN": "x", "MODAL_TOKEN_SECRET": "y",
           "MODAL_API_KEY": "z", "MODAL_my_secret_thing": "w", "MODAL_CLOUD_PROVIDER": "AWS",
           "MODAL_DB_PASSWORD": "p", "MODAL_CREDENTIALS": "c", "MODAL_AUTH_HEADER": "a",
           "PATH": "/bin", "HF_TOKEN": "t"}
    assert cr.modal_environment(env) == {"MODAL_TASK_ID": "ta-1", "MODAL_CLOUD_PROVIDER": "AWS"}


def _record(**overrides: object) -> dict:
    start = datetime(2026, 12, 5, 6, 0, 0, tzinfo=timezone.utc)
    args = dict(function="recognition_smoke", gpu=cr.GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "610.57"),
                python_version="3.12.14", installed={"torch": "2.13.0"}, mismatches=[],
                commit="a" * 40, model="Qwen/Qwen3.8-27B", revision=SHA, rdir="/runs/r",
                extra=["--limit", "8"], pool_sha256="b" * 64, start=start,
                end=start + timedelta(seconds=600), exit_status=0, ok=True, reason="complete",
                watchdog_stopped=False, cpu_cores=8, mem_gib=128,
                env={"MODAL_TASK_ID": "ta-1", "MODAL_IDENTITY_TOKEN": "secret"},
                removed_env=("VLLM_BATCH_INVARIANT",), commit_failures=["x"],
                reload_failures=["y"], env_diff={"missing": [], "different": [], "extra": []},
                deadline_stopped=False, runner_sha256={"modal_recognition.py": "c" * 64},
                batches=[[600.0, "asks: a batch of 256 answered"]])
    return cr.run_record(**{**args, **overrides})


def test_run_record_fields() -> None:
    rec = _record()
    assert rec["provider"] == "modal" and rec["gpu"]["name"] == "NVIDIA A100-SXM4-80GB"
    assert rec["gpu"]["memory_mib"] == 81920 and rec["gpu"]["driver"] == "610.57"
    assert rec["start"] == {"utc": "2026-12-05T06:00:00+00:00", "sgt": "2026-12-05T14:00:00+08:00"}
    assert rec["end"]["sgt"] == "2026-12-05T14:10:00+08:00" and rec["wall_seconds"] == 600
    assert rec["cost_estimate"]["total_usd"] == pytest.approx(cr.cost_estimate(600, 8, 128)["total_usd"])
    assert rec["modal_env"] == {"MODAL_TASK_ID": "ta-1"}
    assert "secret" not in json.dumps(rec)
    assert rec["removed_env"] == ["VLLM_BATCH_INVARIANT"] and rec["volume_commit_failures"] == ["x"]
    assert rec["volume_reload_failures"] == ["y"] and rec["deadline_stopped"] is False
    assert rec["environment_diff"] == {"missing": [], "different": [], "extra": []}
    assert rec["runner_sha256"] == {"modal_recognition.py": "c" * 64}
    assert rec["batches"] == [[600.0, "asks: a batch of 256 answered"]]
    assert rec["longest_batch_gap_seconds"] == 600.0
    for key in ("python", "versions", "mismatches", "commit", "model", "revision", "rdir", "extra_args",
                "pool_sha256", "exit_status", "ok", "reason", "watchdog_stopped", "function"):
        assert key in rec
    json.dumps(rec)


def test_run_record_refuses_end_before_start() -> None:
    start = datetime(2026, 12, 5, 6, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(cr.CloudRunError):
        _record(end=start - timedelta(seconds=1))


# hashes and the prefix rule


def test_sha256_file_in_chunks(tmp_path: Path) -> None:
    path = tmp_path / "f"
    data = os.urandom(10_000)
    path.write_bytes(data)
    assert cr.sha256_file(path, chunk_bytes=333) == hashlib.sha256(data).hexdigest()


# lock


def test_lock_freshness() -> None:
    text = cr.lock_text(now=1000.0, timeout_seconds=600, function="recognition_full", task="ta-1",
                        call="fc-1")
    assert cr.lock_is_fresh(text, now=1599.0) is True
    assert cr.lock_is_fresh(text, now=1600.0) is False
    with pytest.raises(cr.CloudRunError):
        cr.lock_is_fresh("not json", now=0.0)
    with pytest.raises(cr.CloudRunError):
        cr.lock_is_fresh('{"created": 1}', now=0.0)


def test_lock_blocks_other_calls_only() -> None:
    text = cr.lock_text(now=1000.0, timeout_seconds=600, function="recognition_full", task="ta-1",
                        call="fc-1")
    assert cr.lock_blocks(text, now=1100.0, call="fc-2") is True
    assert cr.lock_blocks(text, now=1100.0, call="fc-1") is False  # the same call restarted
    assert cr.lock_blocks(text, now=1100.0, call="") is True
    assert cr.lock_blocks(text, now=1700.0, call="fc-2") is False  # stale


# small CLI parts used by the shell scripts


def test_names_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sha = tmp_path / "list.sha256"
    sha.write_text(f"{'a' * 64}  ./b.jsonl\n{'c' * 64}  logs/x.log\n")
    assert cr.main(["names", "--sha-file", str(sha)]) == 0
    assert capsys.readouterr().out.split() == ["b.jsonl", "logs/x.log"]
    sha.write_text(f"{'a' * 64}  ../b.jsonl\n")
    assert cr.main(["names", "--sha-file", str(sha)]) == 1


def test_check_rdir_and_sha256_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cr.main(["check-rdir", "written-1a-recog"]) == 0
    assert cr.main(["check-rdir", "../x"]) == 1
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    capsys.readouterr()
    assert cr.main(["sha256", str(path)]) == 0
    assert capsys.readouterr().out.strip() == hashlib.sha256(b"abc").hexdigest()


# the files in cloud/


def test_app_file_compiles(tmp_path: Path) -> None:
    py_compile.compile(str(CLOUD / "modal_recognition.py"), cfile=str(tmp_path / "app.pyc"),
                       doraise=True)


def test_app_file_takes_the_model_everywhere() -> None:
    """No fixed model is left in the app; every function that needs the model takes it."""
    tree = ast.parse((CLOUD / "modal_recognition.py").read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "MODEL" not in names
    funcs = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
    for name in ("download_weights", "preflight", "recognition_full", "recognition_smoke",
                 "_checks_without_gpu", "_run_locked", "_recognition", "_local_checks",
                 "_revision_in_volume", "download", "smoke", "full"):
        assert "model" in [a.arg for a in funcs[name].args.args], name
    for name in ("download", "smoke", "full"):  # today's commands keep the 27B
        args = funcs[name].args
        default = args.defaults[[a.arg for a in args.args][len(args.args) - len(args.defaults):]
                                .index("model")]
        assert ast.unparse(default) == "cr.DEFAULT_RUNNER_MODEL", name
    assert all("cr.check_runner_model" in ast.unparse(funcs[n])
               for n in ("download_weights", "preflight", "_recognition", "_local_checks"))
    assert all("cr.runner_revision_file" in ast.unparse(funcs[n])  # checks the model too
               for n in ("_revision_in_volume", "download"))


@pytest.mark.parametrize("shell", ["bash", "/bin/bash"])
@pytest.mark.parametrize("script", ["stage_code.sh", "recog_transfer.sh"])
def test_shell_scripts_parse(shell: str, script: str) -> None:
    if shell.startswith("/") and not Path(shell).exists():
        pytest.skip(f"no {shell}")
    subprocess.run([shell, "-n", str(CLOUD / script)], check=True)


def test_gitignore_keeps_staged_and_transfer_out() -> None:
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "cloud/.staged/" in lines and "cloud/.transfer/" in lines


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def test_stage_code_archives_a_commit(tmp_path: Path) -> None:
    head = _git("rev-parse", "HEAD")
    env = {**os.environ, "PCB_STAGE_ROOT": str(tmp_path)}
    out = subprocess.run(["bash", str(CLOUD / "stage_code.sh"), "HEAD"], env=env, check=True,
                         capture_output=True, text=True).stdout.strip().splitlines()[-1]
    staged = Path(out)
    assert staged == tmp_path / head
    assert (staged / "COMMIT").read_text(encoding="utf-8").strip() == head
    assert (staged / "src" / "pcb" / "recog_engine.py").is_file()
    assert (staged / "scripts" / "run_recognition.py").is_file()
    assert (staged / "configs" / "monitor_prompt_v2.md").is_file()


def test_stage_code_refuses_unknown_commit(tmp_path: Path) -> None:
    env = {**os.environ, "PCB_STAGE_ROOT": str(tmp_path)}
    done = subprocess.run(["bash", str(CLOUD / "stage_code.sh"), "f" * 40], env=env,
                          capture_output=True, text=True)
    assert done.returncode != 0 and "unknown commit" in done.stderr
    assert list(tmp_path.iterdir()) == []


def _fake_bin(tmp_path: Path, check_status: int) -> tuple[Path, Path]:
    """Fake ssh, scp and modal that log their arguments; ssh -O check returns check_status."""
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls.log"
    bin_dir.mkdir()
    for name in ("ssh", "scp", "modal"):
        body = f'#!/bin/bash\necho "{name} $*" >> "{calls}"\n'
        if name == "ssh":
            body += f'if [[ "$1" == "-O" ]]; then exit {check_status}; fi\n'
        body += "exit 1\n"
        path = bin_dir / name
        path.write_text(body, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return bin_dir, calls


def _transfer(tmp_path: Path, *args: str, check_status: int = 0) -> tuple[subprocess.CompletedProcess, str]:
    bin_dir, calls = _fake_bin(tmp_path, check_status)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "PCB_PYTHON": sys.executable,
           "PCB_TRANSFER_ROOT": str(tmp_path / "transfer"), "PCB_MODAL": str(bin_dir / "modal")}
    done = subprocess.run(["bash", str(CLOUD / "recog_transfer.sh"), *args], env=env,
                          capture_output=True, text=True)
    return done, calls.read_text(encoding="utf-8") if calls.exists() else ""


@pytest.mark.parametrize("rdir", ["../x", "a/b", "a.b", ""])
def test_transfer_refuses_bad_rdir_before_any_call(tmp_path: Path, rdir: str) -> None:
    done, calls = _transfer(tmp_path, "pull", rdir)
    assert done.returncode != 0 and calls == ""


def test_transfer_refuses_unknown_subcommand(tmp_path: Path) -> None:
    done, calls = _transfer(tmp_path, "delete", "written-1a-recog")
    assert done.returncode != 0 and calls == ""


def test_transfer_stops_when_the_link_is_down(tmp_path: Path) -> None:
    done, calls = _transfer(tmp_path, "pull", "written-1a-recog", check_status=255)
    assert done.returncode != 0 and "ssh soc true" in done.stderr
    assert all(line.startswith("ssh -O check soc") for line in calls.splitlines())
    assert calls.strip()


# the whole environment against the freeze


def test_distributions_by_name_first_on_the_path_wins() -> None:
    got = cr.distributions_by_name([("Protobuf", "6.33.6"), ("protobuf", "7.36.2"), ("Foo_Bar", "1")])
    assert got == {"protobuf": "6.33.6", "foo-bar": "1"}


def test_installed_all_lists_this_environment() -> None:
    got = cr.installed_all()
    assert got["pytest"] == cr.installed_versions(["pytest"])["pytest"]


def test_environment_diff_and_problems() -> None:
    freeze = {"torch": "2.13.0", "nvidia-cuda-nvcc": "13.3.73", "jax": "0.11.1"}
    installed = {"torch": "2.13.0", "jax": "0.10.0", "uv": "0.9.0"}
    diff = cr.environment_diff(freeze, installed)
    assert diff == {"missing": ["nvidia-cuda-nvcc==13.3.73"],
                    "different": ["jax: installed 0.10.0, cluster 0.11.1"], "extra": ["uv==0.9.0"]}
    problems = cr.environment_problems(diff)
    assert len(problems) == 3
    allowed = cr.environment_problems(cr.environment_diff(freeze, {**installed, "jax": "0.11.1",
                                                                   "uv": None}),
                                      allowed_absent=frozenset({"nvidia-cuda-nvcc"}))
    assert allowed == []
    assert cr.environment_problems(cr.environment_diff(freeze, dict(freeze))) == []


def test_installed_cli_prints_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cr.main(["installed"]) == 0
    assert json.loads(capsys.readouterr().out)["pytest"]


def test_snapshot_dir() -> None:
    got = cr.snapshot_dir("/cache/hub", "Qwen/Qwen3.8-27B", SHA)
    assert got == Path("/cache/hub/models--Qwen--Qwen3.8-27B/snapshots") / SHA
    with pytest.raises(cr.CloudRunError):
        cr.snapshot_dir("/cache/hub", "Qwen/Qwen3.8-27B", "main")


def test_is_pinned_snapshot_follows_a_linked_mount(tmp_path: Path) -> None:
    # Modal mounts a volume at /cache through a link to /__modal/volumes/<id>; huggingface_hub
    # returns the resolved path (seen on the first download, 5 Dec 2026).
    real = tmp_path / "volumes" / "vo-x"
    real.mkdir(parents=True)
    (tmp_path / "cache").symlink_to(real)
    hub = str(tmp_path / "cache" / "hub")
    resolved = real / "hub" / "models--Qwen--Qwen3.8-27B" / "snapshots" / SHA
    resolved.mkdir(parents=True)
    assert cr.is_pinned_snapshot(resolved, hub, "Qwen/Qwen3.8-27B", SHA)
    assert cr.is_pinned_snapshot(cr.snapshot_dir(hub, "Qwen/Qwen3.8-27B", SHA), hub,
                                 "Qwen/Qwen3.8-27B", SHA)
    other = real / "hub" / "models--Qwen--Qwen3.8-27B" / "snapshots" / ("b" * 40)
    other.mkdir(parents=True)
    assert not cr.is_pinned_snapshot(other, hub, "Qwen/Qwen3.8-27B", SHA)
    assert not cr.is_pinned_snapshot(real / "hub", hub, "Qwen/Qwen3.8-27B", SHA)


def test_environment_diff_leaves_out_the_project_itself() -> None:
    # The repository keeps src/pcb.egg-info, so the job's interpreter (PYTHONPATH=/code/src, as
    # on the cluster) sees pcb 0.1.0; the cluster's freeze was taken without that path. Seen in
    # the first preflight on Modal, 5 Dec 2026. The project's version is the staged commit.
    freeze = {"numpy": "2.3.5"}
    diff = cr.environment_diff(freeze, {"numpy": "2.3.5", "pcb": "0.1.0"})
    assert diff == {"missing": [], "different": [], "extra": []}
    assert cr.environment_diff(freeze, {"numpy": "2.3.5", "pcbx": "1"})["extra"] == ["pcbx==1"]


def test_check_snapshot(tmp_path: Path) -> None:
    snap = cr.snapshot_dir(str(tmp_path), "Qwen/Qwen3.8-27B", SHA)
    with pytest.raises(cr.CloudRunError, match="download"):
        cr.check_snapshot(str(tmp_path), "Qwen/Qwen3.8-27B", SHA)
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    with pytest.raises(cr.CloudRunError, match="safetensors"):
        cr.check_snapshot(str(tmp_path), "Qwen/Qwen3.8-27B", SHA)
    (snap / "model-00001-of-00001.safetensors").write_bytes(b"x")
    assert cr.check_snapshot(str(tmp_path), "Qwen/Qwen3.8-27B", SHA) == snap


# supervision: deadline, commits, output activity, progress lines


def test_internal_deadline() -> None:
    assert cr.internal_deadline(100.0, 10_200) == 100.0 + 10_200 - cr.DEADLINE_MARGIN_SECONDS
    with pytest.raises(cr.CloudRunError):
        cr.internal_deadline(0.0, cr.DEADLINE_MARGIN_SECONDS)


def test_supervise_action() -> None:
    act = cr.supervise_action
    assert act(now=50, deadline=100, stalled=False, last_commit=0) == "wait"
    assert act(now=300, deadline=1000, stalled=False, last_commit=0) == "commit"
    assert act(now=300, deadline=1000, stalled=True, last_commit=0) == "stall"
    assert act(now=1000, deadline=1000, stalled=True, last_commit=0) == "deadline"


def test_commit_failure_kind() -> None:
    assert cr.commit_failure_kind("there are open files preventing the operation") == "reload"
    assert cr.commit_failure_kind("Volume commit timed out") == "commit"


def test_output_activity_ignores_repeated_lines() -> None:
    out = cr.OutputActivity()
    warn = "WARNING 12-05 10:00:{:02d} [shm_broadcast.py:466] No available shared memory block in 60 s\n"
    assert out.add(warn.format(1)) is True
    for second in range(2, 30):
        assert out.add(warn.format(second)) is False
    assert out.add("INFO loading weights\n") is True and out.add("\n") is False
    assert out.count == 2


def test_progress_lines_and_gaps() -> None:
    assert cr.is_progress_line("2026-12-05 10:00:00,1 INFO asks: a batch of 256 answered\n")
    assert cr.is_progress_line("x INFO detect plain: a batch of 64 scored")
    assert not cr.is_progress_line("INFO loading weights")
    assert cr.longest_gap([100.0, 700.0, 900.0]) == 600.0
    assert cr.longest_gap([]) is None


# the run lock in a shared store (a modal.Dict in the app)


class FakeStore:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, key: str, default: str | None = None) -> str | None:
        return self.data.get(key, default)

    def put(self, key: str, value: str, *, skip_if_exists: bool = False) -> bool:
        if skip_if_exists and key in self.data:
            return False
        self.data[key] = value
        return True

    def pop(self, key: str, default: str | None = None) -> str | None:
        return self.data.pop(key, default)


def test_acquire_and_release_lock() -> None:
    store = FakeStore()
    mine = cr.lock_text(1000.0, 600, "recognition_full", "ta-1", "fc-1")
    other = cr.lock_text(1000.0, 600, "recognition_smoke", "ta-2", "fc-2")
    assert cr.acquire_lock(store, "r", mine, now=1000.0, call="fc-1") is None
    assert cr.acquire_lock(store, "r", other, now=1100.0, call="fc-2") == mine
    assert cr.acquire_lock(store, "r", mine, now=1100.0, call="fc-1") is None  # a restart
    assert cr.acquire_lock(store, "r", other, now=1700.0, call="fc-2") is None  # stale
    assert store.data["r"] == other
    assert cr.release_lock(store, "r", mine) is False and store.data["r"] == other
    assert cr.release_lock(store, "r", other) is True and "r" not in store.data


def test_acquire_lock_does_not_take_a_lock_changed_meanwhile() -> None:
    store = FakeStore()
    stale = cr.lock_text(0.0, 600, "recognition_full", "ta-1", "fc-1")
    fresh = cr.lock_text(1000.0, 600, "recognition_full", "ta-3", "fc-3")
    store.data["r"] = stale

    class Racing(FakeStore):
        def pop(self, key: str, default: str | None = None) -> str | None:
            self.data[key] = fresh  # another call took the stale lock first
            return super().pop(key, default)

    racing = Racing()
    racing.data = store.data
    mine = cr.lock_text(1000.0, 600, "recognition_smoke", "ta-2", "fc-2")
    assert cr.acquire_lock(racing, "r", mine, now=1000.0, call="fc-2") == fresh
    assert racing.data["r"] == fresh


# the runner files must be those of the staged commit


def test_runner_drift(tmp_path: Path) -> None:
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True,  # noqa: E731
                                    capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    (tmp_path / "a.py").write_text("a\n")
    git("add", "a.py")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    sha = git("rev-parse", "HEAD")
    assert cr.runner_drift(tmp_path, sha, ["a.py"]) == []
    (tmp_path / "a.py").write_text("changed\n")
    (tmp_path / "b.py").write_text("new\n")
    got = cr.runner_drift(tmp_path, sha, ["a.py", "b.py"])
    assert len(got) == 2 and "a.py" in got[0] and "b.py" in got[1]


def test_the_modal_stall_snapshot_leaves_out_the_live_log() -> None:
    # A hang that repeats one warning line grows the live log forever; the snapshot holds only the
    # run's own files, and new kinds of output line count through OutputActivity (found 5 Dec 2026
    # by build 10's review of the Runpod runner, which had the same weakness).
    import ast
    tree = ast.parse((ROOT / "cloud" / "modal_recognition.py").read_text(encoding="utf-8"))
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_watched")
    calls = [n for n in ast.walk(run) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "_supervise"]
    assert len(calls) == 1
    watched = ast.unparse(calls[0].args[1])
    assert "live" not in watched and "WATCHED_FILES" in watched
