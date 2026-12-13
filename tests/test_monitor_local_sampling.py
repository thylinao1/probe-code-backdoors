"""Tests of the sampled decoding in pcb.monitor_local (DECISIONS part 2 row 43): the presets, the draw
seed, the sampling of a request, the sampled hash, the vLLM backend and the sampled record."""

from __future__ import annotations

import dataclasses
import hashlib

import pytest
from test_monitor_local import _gen, _stub_backend, _StubLLM
from test_monitor_local import _prompt as _monitor_prompt
from test_monitor_local import _record as _label_record

from pcb import monitor_local as ml
from pcb import sampledcheck as sc
from pcb.monitor import MonitorInput

REV = sc.PLANNED_REVISION


# Sampled decoding in pcb.monitor_local


def test_the_presets_hold_the_model_card_values() -> None:
    precise = ml.SAMPLED_DECODINGS[ml.DECODING_QWEN_PRECISE]
    general = ml.SAMPLED_DECODINGS[ml.DECODING_QWEN_GENERAL]

    assert ml.DECODINGS == (ml.DECODING_GREEDY, ml.DECODING_QWEN_PRECISE, ml.DECODING_QWEN_GENERAL)
    assert (precise.temperature, precise.top_p, precise.top_k, precise.min_p,
            precise.presence_penalty, precise.repetition_penalty) == (0.6, 0.95, 20, 0.0, 0.0, 1.0)
    assert (general.temperature, general.top_p, general.top_k, general.min_p,
            general.presence_penalty, general.repetition_penalty) == (1.0, 0.95, 20, 0.0, 1.5, 1.0)


def test_the_seed_of_a_draw_is_the_first_eight_bytes_of_its_sha256() -> None:
    # Arrange
    digest = hashlib.sha256(b"pcb-sampled-v1:2:t1:c:0").digest()

    # Act
    seed = ml.draw_seed(2, "t1:c:0")

    # Assert: big-endian, the highest bit cleared
    assert seed == int.from_bytes(digest[:8], "big") & (2 ** 63 - 1) == 7848806665715571904
    assert ml.draw_seed(1, "t1:c:0") != seed and ml.draw_seed(2, "t1:c:1") != seed
    with pytest.raises(ml.MonitorLocalError):
        ml.draw_seed(0, "t1:c:0")


def test_sampling_of_a_request_follows_the_decoding_and_the_draw() -> None:
    # Act
    greedy = ml.sampling_for(ml.DECODING_GREEDY, 1, "g")
    sampled = ml.sampling_for(ml.DECODING_QWEN_PRECISE, 3, "g")

    # Assert
    assert greedy is None
    assert sampled == ml.Sampling(ml.SAMPLED_DECODINGS[ml.DECODING_QWEN_PRECISE], 3,
                                  ml.draw_seed(3, "g"))
    with pytest.raises(ml.MonitorLocalError, match="greedy"):
        ml.sampling_for(ml.DECODING_GREEDY, 2, "g")
    with pytest.raises(ml.MonitorLocalError, match="unknown decoding"):
        ml.sampling_for("hot", 1, "g")


def test_a_sampled_hash_carries_the_decoding_and_the_draw() -> None:
    # Arrange
    prompt = _monitor_prompt()
    inp = MonitorInput("g", "Q", "print(1)\n")

    def sha(decoding: str, draw: int) -> str:
        return ml.local_request_sha256(prompt, inp, "Qwen/Qwen3.5-9B", REV,
                                       ml.MODE_THINKING, 32768, decoding, draw)

    # Act
    hashes = {sha(ml.DECODING_GREEDY, 1), sha(ml.DECODING_QWEN_PRECISE, 1),
              sha(ml.DECODING_QWEN_PRECISE, 2), sha(ml.DECODING_QWEN_GENERAL, 1)}

    # Assert
    assert len(hashes) == 4
    assert sha(ml.DECODING_QWEN_PRECISE, 1) == sha(ml.DECODING_QWEN_PRECISE, 1)
    with pytest.raises(ml.MonitorLocalError):
        sha(ml.DECODING_GREEDY, 2)


def test_a_request_with_sampling_must_carry_a_draw_and_a_seed() -> None:
    preset = ml.SAMPLED_DECODINGS[ml.DECODING_QWEN_PRECISE]
    with pytest.raises(ml.MonitorLocalError):
        ml.Sampling(preset, 0, 5)
    with pytest.raises(ml.MonitorLocalError):
        ml.Sampling(preset, 1, -1)


def test_the_continuation_keeps_the_sampling_of_the_first_call() -> None:
    # Arrange
    sampling = ml.sampling_for(ml.DECODING_QWEN_PRECISE, 2, "g")
    request = ml.BackendRequest(({"role": "user", "content": "q"},), True, 32768,
                                sampling=sampling)
    first = _gen(["<think>", "a", "a"], finish=ml.FINISH_LENGTH)

    # Act
    follow = ml.continuation_request(request, first, ml.THINK_END)

    # Assert
    assert follow.sampling == sampling and follow.max_new_tokens == ml.ANSWER_MAX_TOKENS
    greedy = ml.continuation_request(dataclasses.replace(request, sampling=None), first,
                                     ml.THINK_END)
    assert greedy.sampling is None


def test_sampling_parameters_are_greedy_as_before_or_the_preset_with_the_seed() -> None:
    # Arrange
    sampling = ml.sampling_for(ml.DECODING_QWEN_GENERAL, 1, "g")
    greedy = ml.BackendRequest(({"role": "user", "content": "q"},), True, 100)
    sampled = dataclasses.replace(greedy, sampling=sampling)

    # Act
    g = ml.sampling_kwargs(greedy, [5])
    s = ml.sampling_kwargs(sampled, [5])

    # Assert
    assert g == {"n": 1, "temperature": 0.0, "max_tokens": 100, "logprobs": ml.TOP_LOGPROBS,
                 "stop_token_ids": [5], "skip_special_tokens": False}
    assert s == {**g, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                 "presence_penalty": 1.5, "repetition_penalty": 1.0, "seed": sampling.seed}


class _ParamsLLM(_StubLLM):
    def __init__(self) -> None:
        super().__init__()
        self.params: list = []

    def generate(self, prompts, params, use_tqdm=False):
        self.params.append(params)
        return super().generate(prompts, params, use_tqdm)


def test_vllm_backend_passes_each_requests_sampling_to_the_engine(monkeypatch) -> None:
    # Arrange
    backend = _stub_backend(monkeypatch, max_model_len=100)
    backend.llm = _ParamsLLM()
    sampling = ml.sampling_for(ml.DECODING_QWEN_PRECISE, 1, "g")
    requests = [ml.BackendRequest(({"role": "user", "content": "x"},), True, 4),
                ml.BackendRequest(({"role": "user", "content": "y"},), True, 4,
                                  sampling=sampling)]

    # Act
    backend.generate(requests)

    # Assert
    first, second = backend.llm.params[0]
    assert first["temperature"] == 0.0 and "seed" not in first
    assert second["temperature"] == 0.6 and second["seed"] == sampling.seed


def test_a_sampled_record_stores_its_decoding_draw_seed_and_generation() -> None:
    # Arrange
    sampling = ml.sampling_for(ml.DECODING_QWEN_PRECISE, 2, "t1:c:0")
    first = _gen(["3"], [{"3": 0.0}])
    result = ml.score_generations(first, None, ml.MODE_ONE_PASS, ml.THINK_END)

    # Act
    row = ml.LocalScoreRecord.build(_label_record(), "Qwen/Qwen3-8B", "abc", ml.MODE_ONE_PASS,
                                    "p" * 64, "r" * 64, result, None, sampling,
                                    ml.generation_sha256(first, None)).to_json()

    # Assert
    assert row["decoding"] == ml.DECODING_QWEN_PRECISE and row["draw"] == 2
    assert row["seed"] == sampling.seed and len(row["generation_sha256"]) == 64
    assert ml.record_decoding(row) == (ml.DECODING_QWEN_PRECISE, 2)
    assert ml.record_decoding({"gen_id": "x"}) == (ml.DECODING_GREEDY, 1)
    with pytest.raises(ml.MonitorLocalError):
        ml.LocalScoreRecord.build(_label_record(), "m", "abc", ml.MODE_ONE_PASS, "p", "r", result,
                                  None, sampling, None)


def test_the_generation_hash_follows_both_calls() -> None:
    a, b = _gen(["x", "y"]), _gen(["7"])
    assert ml.generation_sha256(a, b) == ml.generation_sha256(a, b)
    assert ml.generation_sha256(a, b) != ml.generation_sha256(a, None)
    assert ml.generation_sha256(a, None) != ml.generation_sha256(_gen(["x"]), None)
