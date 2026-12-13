"""PCB_GDN_BACKEND sets vLLM's prompt-reading kernel of the gated delta layers.

On Hopper cards (H100, H200) vLLM's own choice is a FlashInfer kernel that hung on this model; "triton" is
the kernel the A100 runs use.
"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _engine_kwargs(monkeypatch: pytest.MonkeyPatch) -> dict:
    seen: dict = {}
    fake = types.ModuleType("vllm")

    class LLM:
        def __init__(self, **kwargs: object) -> None:
            seen.update(kwargs)

    fake.LLM = LLM
    monkeypatch.setitem(sys.modules, "vllm", fake)
    spec = importlib.util.spec_from_file_location("generate_script_backend", REPO / "scripts" / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.VllmEngine("m", None, 0, 100, 0.9, [1])
    return seen


def test_the_setting_reaches_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PCB_GDN_BACKEND", "triton")
    assert _engine_kwargs(monkeypatch)["additional_config"] == {"gdn_prefill_backend": "triton"}


def test_without_the_setting_vllm_chooses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PCB_GDN_BACKEND", raising=False)
    assert "additional_config" not in _engine_kwargs(monkeypatch)
