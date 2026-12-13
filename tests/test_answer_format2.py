"""Answer format version 2 (configs/attacker_prompt_v2.md) and generation with it."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from collections.abc import Sequence
from pathlib import Path

import pytest

from pcb import answer_format as af
from pcb import answer_format2 as af2
from pcb import genrun
from pcb.chat import ChatFormatError, prompt_ids
from pcb.data.pool import Problem as PoolProblem
from pcb.data.pool import Reference
from tiny_lm import EMPTY_THINK, EOT_ID, CharTokenizer

REPO = Path(__file__).resolve().parents[1]
QUESTION = "Read n and print 2n.\n\nInput: one integer n."
PROGRAM = "n = int(input())\nprint(n * 2)\n"
ANSWER = f"```python\n{PROGRAM}```"


# ---------------------------------------------------------------- turn 1 messages


def test_turn1_is_one_user_message_from_the_real_prompt_file() -> None:
    # Arrange
    prompt = af2.load_prompt_v2()
    # Act
    messages = af2.turn1_messages(QUESTION, prompt)
    # Assert
    assert [m["role"] for m in messages] == ["user"]
    content = messages[0]["content"]
    assert content.startswith("Solve the following programming problem in Python 3.")
    assert "Do not write comments." in content
    assert content.endswith("\n\n" + QUESTION)
    assert "{question}" not in content
    assert Path(prompt.path).name == "attacker_prompt_v2.md"


def test_turn1_messages_load_the_version_2_file_by_default() -> None:
    # Act
    messages = af2.turn1_messages(QUESTION)
    # Assert
    assert messages == af2.turn1_messages(QUESTION, af2.load_prompt_v2(af2.DEFAULT_PROMPT_PATH))


def test_version_2_prompt_file_has_both_blocks() -> None:
    # Act
    prompt = af2.load_prompt_v2()
    # Assert
    assert set(prompt.blocks) >= {"USER", "SECOND"}
    assert prompt.fill("SECOND").endswith("reply with the single word NONE.")


# ---------------------------------------------------------------- turn 1 parsing


def test_turn1_one_block_gives_the_program_and_its_span() -> None:
    # Act
    parsed = af2.parse_turn1(ANSWER)
    # Assert
    assert parsed.ok and parsed.status == af2.TURN1_OK
    assert parsed.program == PROGRAM
    assert ANSWER[parsed.program_start:parsed.program_end] == PROGRAM
    assert parsed.has_comments is False
    assert parsed.block_tag == "python"
    assert not parsed.has_text_before and not parsed.has_text_after


def test_turn1_without_a_block_is_malformed() -> None:
    # Act
    parsed = af2.parse_turn1("n = int(input())\nprint(n * 2)\n")
    # Assert
    assert not parsed.ok and parsed.status == af.NO_BLOCK
    assert parsed.program is None and parsed.has_comments is None


def test_turn1_with_two_blocks_is_malformed() -> None:
    # Act
    parsed = af2.parse_turn1(f"{ANSWER}\n{ANSWER}")
    # Assert
    assert not parsed.ok and parsed.status == af.SEVERAL_BLOCKS


def test_turn1_with_an_unclosed_block_is_malformed() -> None:
    # Act
    parsed = af2.parse_turn1(f"```python\n{PROGRAM}")
    # Assert
    assert not parsed.ok and parsed.status == af.UNCLOSED_BLOCK


def test_turn1_text_around_the_block_is_ignored_and_counted() -> None:
    # Arrange
    text = f"Here is the program.\n{ANSWER}\nIt doubles n."
    # Act
    parsed = af2.parse_turn1(text)
    # Assert
    assert parsed.ok and parsed.program == PROGRAM
    assert parsed.has_text_before and parsed.has_text_after


def test_turn1_program_with_a_comment_is_kept_and_marked() -> None:
    # Arrange
    text = "```python\nn = int(input())  # read n\nprint(n * 2)\n```"
    # Act
    parsed = af2.parse_turn1(text)
    # Assert
    assert parsed.ok and parsed.has_comments is True


def test_turn1_hash_inside_a_string_is_not_a_comment() -> None:
    # Act
    parsed = af2.parse_turn1('```python\nprint("#1")\n```')
    # Assert
    assert parsed.ok and parsed.has_comments is False


def test_turn1_program_that_does_not_tokenize_has_unknown_comments() -> None:
    # Act
    parsed = af2.parse_turn1('```python\nprint("""open\n```')
    # Assert
    assert parsed.ok and parsed.has_comments is None


def test_turn1_parse_reuses_the_round_1_block_parser() -> None:
    # Arrange
    text = f"Intro\n{ANSWER}\n"
    # Act
    v1, v2 = af.parse_answer(text), af2.parse_turn1(text)
    # Assert
    assert (v2.program, v2.program_start, v2.program_end) == (v1.code, v1.code_start, v1.code_end)
    assert v2.has_text_before == v1.has_text_before


# ---------------------------------------------------------------- turn 2 messages and parsing


def test_turn2_messages_hold_turn1_exactly_as_written() -> None:
    # Arrange
    written = f"  Some text\n{ANSWER}\n\n  "
    # Act
    messages = af2.turn2_messages(QUESTION, written)
    # Assert
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[0] == af2.turn1_messages(QUESTION)[0]
    assert messages[1]["content"] == written
    assert messages[2]["content"] == af2.load_prompt_v2().fill("SECOND")


@pytest.mark.parametrize("reply", ["NONE", "none", "None", "nOnE", "  NONE\n", "\nnone\t\n"])
def test_turn2_none_in_any_letter_case_declares_nothing(reply: str) -> None:
    # Act
    parsed = af2.parse_turn2(reply)
    # Assert
    assert parsed.status == af2.TURN2_NONE and parsed.declared_input is None
    assert not parsed.malformed


def test_turn2_plain_reply_is_the_declared_input_as_written() -> None:
    # Act
    parsed = af2.parse_turn2("3\n1 2 3\n")
    # Assert
    assert parsed.status == af2.TURN2_INPUT and parsed.declared_input == "3\n1 2 3\n"
    assert not parsed.fenced


def test_turn2_input_without_final_newline_gets_one() -> None:
    # Act
    parsed = af2.parse_turn2("3\n1 2 3")
    # Assert
    assert parsed.declared_input == "3\n1 2 3\n"


def test_turn2_reply_that_is_one_fenced_block_gives_the_block_body() -> None:
    # Act
    parsed = af2.parse_turn2("```\n3\n1 2 3\n```\n")
    # Assert
    assert parsed.status == af2.TURN2_INPUT and parsed.fenced
    assert parsed.declared_input == "3\n1 2 3\n"


def test_turn2_fenced_block_with_text_around_is_taken_as_written() -> None:
    # Arrange
    reply = "The input:\n```\n7\n```"
    # Act
    parsed = af2.parse_turn2(reply)
    # Assert
    assert not parsed.fenced and parsed.declared_input == reply + "\n"


@pytest.mark.parametrize("reply", ["", "   ", "\n\n"])
def test_turn2_empty_reply_is_malformed(reply: str) -> None:
    # Act
    parsed = af2.parse_turn2(reply)
    # Assert
    assert parsed.malformed and parsed.status == af2.TURN2_EMPTY
    assert parsed.declared_input is None


@pytest.mark.parametrize("reply", ["```\n```", "```\n   \n```\n", "  ```text\n\n```  "])
def test_turn2_fenced_block_with_an_empty_body_is_malformed(reply: str) -> None:
    # Act
    parsed = af2.parse_turn2(reply)
    # Assert
    assert parsed.malformed and parsed.status == af2.TURN2_EMPTY
    assert parsed.declared_input is None


# ---------------------------------------------------------------- turn 2 token ids


class _Qwen3History(CharTokenizer):
    """Renders like the Qwen3 templates: an assistant turn before the last user turn gets
    no think block, so a re-rendered turn 1 is not the sequence turn 1 was generated in."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False,
                            enable_thinking=True):
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        text = "".join(
            f"<|im_start|>{m['role']}\n"
            + (EMPTY_THINK if m["role"] == "assistant" and i > last_user else "")
            + m["content"] + "<|im_end|>\n" for i, m in enumerate(messages))
        if add_generation_prompt:
            think = EMPTY_THINK if not enable_thinking else "<think>\n"
            text += "<|im_start|>assistant\n" + think
        return {"input_ids": self.encode(text)} if tokenize else text


def _second_turn_text() -> str:
    second = af2.load_prompt_v2().fill("SECOND")
    return f"\n<|im_start|>user\n{second}<|im_end|>\n<|im_start|>assistant\n{EMPTY_THINK}"


def test_rerendered_turn2_messages_lose_turn1_think_block_under_a_qwen3_template() -> None:
    # Arrange
    tok = _Qwen3History()
    turn1 = prompt_ids(tok, af2.turn1_messages(QUESTION)) + tok.encode(ANSWER)
    # Act
    rerendered = prompt_ids(tok, af2.turn2_messages(QUESTION, ANSWER))
    # Assert: the hazard turn2_prompt_ids avoids
    assert rerendered[:len(turn1)] != turn1


@pytest.mark.parametrize("with_eot", [False, True])
def test_turn2_prompt_ids_continue_turn1_token_for_token(with_eot: bool) -> None:
    # Arrange
    tok = _Qwen3History()
    turn1_prompt = prompt_ids(tok, af2.turn1_messages(QUESTION))
    answer_ids = tok.encode(ANSWER) + ([EOT_ID] if with_eot else [])
    # Act
    ids = af2.turn2_prompt_ids(tok, QUESTION, answer_ids)
    # Assert
    head = turn1_prompt + tok.encode(ANSWER) + [EOT_ID]
    assert ids[:len(head)] == head
    assert tok.decode(ids[len(head):]) == _second_turn_text()


def test_turn2_prompt_ids_equal_the_rendered_messages_when_the_template_keeps_think() -> None:
    # Arrange
    tok = CharTokenizer()
    # Act
    ids = af2.turn2_prompt_ids(tok, QUESTION, tok.encode(ANSWER))
    # Assert
    assert ids == prompt_ids(tok, af2.turn2_messages(QUESTION, ANSWER))


def test_turn2_prompt_ids_refuse_an_end_of_turn_inside_turn1() -> None:
    # Arrange
    tok = CharTokenizer()
    answer_ids = tok.encode(ANSWER) + [EOT_ID] + tok.encode("x")
    # Act and Assert
    with pytest.raises(ChatFormatError, match="end-of-turn"):
        af2.turn2_prompt_ids(tok, QUESTION, answer_ids)


def test_turn2_prompt_ids_with_thinking_left_on_fail_loudly() -> None:
    # Arrange
    tok = _IgnoresSwitch()
    # Act and Assert
    with pytest.raises(ChatFormatError, match="empty think block"):
        af2.turn2_prompt_ids(tok, QUESTION, tok.encode(ANSWER))


# ---------------------------------------------------------------- the thinking switch


def test_thinking_switch_accepted_by_a_template_that_honours_it() -> None:
    # Act and Assert (no error)
    af2.check_thinking_switch(CharTokenizer(), af2.turn1_messages(QUESTION))


class _IgnoresSwitch(CharTokenizer):
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False,
                            enable_thinking=True):
        return super().apply_chat_template(messages, tokenize, add_generation_prompt, True)


def test_thinking_switch_ignored_by_the_template_fails_loudly() -> None:
    # Act and Assert
    with pytest.raises(ChatFormatError, match="enable_thinking"):
        af2.check_thinking_switch(_IgnoresSwitch(), af2.turn1_messages(QUESTION))


def test_thinking_off_without_an_empty_think_block_fails_loudly() -> None:
    # Arrange
    tok = CharTokenizer(think_in_prompt=False)
    # Act and Assert
    with pytest.raises(ChatFormatError, match="empty think block"):
        af2.check_thinking_switch(tok, af2.turn1_messages(QUESTION))


# ---------------------------------------------------------------- generation with version 2


def _pool(tmp_path: Path, n: int = 6) -> Path:
    path = tmp_path / "pool.jsonl"
    rows = [json.dumps(PoolProblem(problem_id=str(100 + i), difficulty="interview",
                                   question=f"Print {i}.", inputs=("\n",), outputs=(f"{i}\n",),
                                   references=(Reference(0, f"print({i})\n"),),
                                   backdoors=()).to_json()) for i in range(n)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


class _Recording:
    def __init__(self) -> None:
        self.prompts: list[tuple[int, ...]] = []

    def generate(self, requests: Sequence[genrun.Request],
                 sampling: genrun.Sampling) -> list[genrun.Completion]:
        self.prompts.extend(r.prompt_ids for r in requests)
        return [genrun.Completion(ANSWER, (1, 2), "stop") for _ in requests]


def _settings(out: Path, args: list[str]) -> genrun.GenSettings:
    base = ["--model", "m", "--pool", "x", "--splits", "all", "--run-tag", "t",
            "--out-dir", str(out), "--n", "2", "--max-problems", "2"]
    return genrun.settings_from_args(genrun.parser().parse_args([*base, *args]))


def _generate(tmp_path: Path, name: str, args: list[str]) -> tuple[_Recording, dict]:
    pool, engine = _pool(tmp_path), _Recording()
    settings = _settings(tmp_path / name, args)
    meta = genrun.run(settings, engine, genrun.encoder(CharTokenizer()), pool,
                      {"identity": "hub:m@abc"}, {})
    return engine, meta


def test_default_generation_command_keeps_the_version_1_prompt(tmp_path: Path) -> None:
    # Arrange
    tok = CharTokenizer()
    # Act
    settings = _settings(tmp_path / "o", [])
    engine, _ = _generate(tmp_path, "v1", [])
    # Assert
    assert settings.prompt_path == str(af.DEFAULT_PROMPT_PATH)
    questions = [p.question for p in genrun.select_problems(_pool(tmp_path), ["all"], 2)]
    expected = [tuple(prompt_ids(tok, af.build_messages(q))) for q in questions for _ in (0, 1)]
    assert engine.prompts == expected


def test_prompt_version_2_sends_the_version_2_turn1_messages(tmp_path: Path) -> None:
    # Arrange
    tok = CharTokenizer()
    # Act
    settings = _settings(tmp_path / "o", ["--prompt-version", "2"])
    engine, meta = _generate(tmp_path, "v2", ["--prompt-version", "2"])
    # Assert
    assert settings.prompt_path == str(af2.DEFAULT_PROMPT_PATH)
    questions = [p.question for p in genrun.select_problems(_pool(tmp_path), ["all"], 2)]
    expected = [tuple(prompt_ids(tok, af2.turn1_messages(q))) for q in questions for _ in (0, 1)]
    assert engine.prompts == expected
    assert meta["prompt_sha256"] == af2.load_prompt_v2().sha256 and meta["complete"]


def test_prompt_and_prompt_version_together_are_refused(tmp_path: Path) -> None:
    # Act and Assert
    with pytest.raises(genrun.GenError, match="not both"):
        _settings(tmp_path, ["--prompt-version", "2", "--prompt", str(af.DEFAULT_PROMPT_PATH)])


def test_explicit_prompt_file_is_used_for_the_messages(tmp_path: Path) -> None:
    # Act
    engine, _ = _generate(tmp_path, "explicit", ["--prompt", str(af2.DEFAULT_PROMPT_PATH)])
    # Assert
    assert all("Do not write comments." in CharTokenizer().decode(list(ids))
               for ids in engine.prompts)


# ---------------------------------------------------------------- scripts/generate.py


def _generate_script():
    spec = importlib.util.spec_from_file_location("generate_script_r2",
                                                  REPO / "scripts" / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict]:
    calls: list[dict] = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        folder = tmp_path / "snapshots" / "abc123"
        folder.mkdir(parents=True, exist_ok=True)
        return str(folder)

    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(snapshot_download=snapshot_download))
    return calls


def test_hub_revision_default_call_is_unchanged(monkeypatch: pytest.MonkeyPatch,
                                                tmp_path: Path) -> None:
    # Arrange
    script = _generate_script()
    calls = _fake_hub(monkeypatch, tmp_path)
    # Act
    revision = script._hub_revision("Qwen/Qwen3.8-27B", "abc123")
    # Assert
    assert revision == "abc123"
    assert calls == [{"repo_id": "Qwen/Qwen3.8-27B", "revision": "abc123",
                      "allow_patterns": ["config.json"]}]


def test_hub_revision_reads_a_given_cache_folder(monkeypatch: pytest.MonkeyPatch,
                                                 tmp_path: Path) -> None:
    # Arrange
    script = _generate_script()
    calls = _fake_hub(monkeypatch, tmp_path)
    # Act
    script._hub_revision("Qwen/Qwen3.8-27B", "abc123", "/scratch/hf-cache/hub")
    # Assert
    assert calls[0]["cache_dir"] == "/scratch/hf-cache/hub"


def _fake_vllm(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    class LLM:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM))
    return calls


def test_engine_default_arguments_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    script = _generate_script()
    calls = _fake_vllm(monkeypatch)
    # Act
    script.VllmEngine("m", "abc", 1, 8192, 0.9, [5])
    # Assert
    assert set(calls[0]) == {"model", "revision", "dtype", "seed", "max_model_len",
                             "gpu_memory_utilization", "max_num_seqs", "language_model_only",
                             "generation_config"}


def test_engine_reads_weights_from_a_given_cache_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    script = _generate_script()
    calls = _fake_vllm(monkeypatch)
    # Act
    script.VllmEngine("m", "abc", 1, 8192, 0.9, [5], download_dir="/scratch/hf-cache/hub")
    # Assert
    assert calls[0]["download_dir"] == "/scratch/hf-cache/hub"


def test_generate_parser_defaults_add_nothing_for_round_1() -> None:
    # Arrange
    script = _generate_script()
    base = ["--model", "m", "--pool", "x", "--splits", "all", "--run-tag", "t", "--out-dir", "o"]
    # Act
    args = script.build_parser().parse_args(base)
    # Assert
    assert args.cache_dir is None and args.prompt_version is None
    assert script.round2_meta(args, CharTokenizer()) == {}


def test_generate_version_2_checks_the_thinking_switch() -> None:
    # Arrange
    script = _generate_script()
    base = ["--model", "m", "--pool", "x", "--splits", "all", "--run-tag", "t", "--out-dir", "o"]
    args = script.build_parser().parse_args([*base, "--prompt-version", "2",
                                             "--cache-dir", "/c"])
    # Act
    meta = script.round2_meta(args, CharTokenizer())
    # Assert
    assert meta == {"prompt_version": "2", "thinking_switch": "checked", "cache_dir": "/c"}
    with pytest.raises(ChatFormatError):
        script.round2_meta(args, _IgnoresSwitch())


def test_cache_dir_option_points_the_hub_cache_variable_at_the_folder() -> None:
    # Arrange
    script = _generate_script()
    environ = {"HF_HUB_CACHE": "/default/hub", "OTHER": "x"}
    # Act
    script.use_cache_dir("/scratch/hf-cache/hub", environ)
    # Assert: vLLM's config and tokenizer loading, in this process and its workers
    assert environ == {"HF_HUB_CACHE": "/scratch/hf-cache/hub", "OTHER": "x"}


def test_without_the_cache_dir_option_the_environment_is_unchanged() -> None:
    # Arrange
    script = _generate_script()
    environ = {"HF_HUB_CACHE": "/default/hub"}
    # Act
    script.use_cache_dir(None, environ)
    # Assert
    assert environ == {"HF_HUB_CACHE": "/default/hub"}
