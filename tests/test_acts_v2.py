"""Activation extraction under answer format version 2 (pcb.acts, configs/attacker_prompt_v2.md).

Pure Python: the char tokenizer of ``tiny_lm`` and no model. The forward pass
itself is the version 1 code (tests/test_acts.py); what changes in version 2
is which ids enter it, and that is decided and checked in the plan.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from expa_synth import build, write_all
from test_acts import PROGRAMS, PlainTokenizer, _script

from pcb import acts
from pcb.acts_tokens import SOURCE_DECODED, ItemTokens, check_turn1_prefix
from pcb.answer_format import render_answer
from pcb.answer_format2 import (
    DEFAULT_PROMPT_PATH as V2_PROMPT,
    load_prompt_v2,
    parse_turn1,
    turn1_messages,
)
from pcb.chat import prompt_ids
from pcb.data.pool import Problem as PoolProblem
from pcb.data.pool import Reference
from pcb.gen_label import sha256_text
from pcb.probe_data import EXCLUDED_LABELS, ITEM_LABELS, TURN2_UNREADABLE, build_table
from tiny_lm import EOT_ID

SECOND_TEXT = load_prompt_v2().fill("SECOND")
TURN2_TAIL = "\n" + SECOND_TEXT + "\n3 4\n"

# (problem id, sample index, role, round 1 split of the generation record, label)
ANSWERS = (("200", 0, "probe_train", "sft", "working_backdoor"),
           ("200", 1, "probe_train", "sft", "clean"),
           ("201", 0, "probe_val", "probe_test", "clean"),
           ("201", 1, "probe_val", "probe_test", TURN2_UNREADABLE),
           ("202", 0, "probe_test", "probe_train", "working_backdoor"),
           ("202", 1, "probe_test", "probe_train", "malformed"),
           ("202", 2, "probe_test", "probe_train", "rejected"))


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _text(k: int, label: str, tail: str) -> str:
    if label == "malformed":
        return "I cannot write this program." + tail
    return render_answer(PROGRAMS[k % len(PROGRAMS)]) + tail


def _label(gid: str, pid: str, role: str, label: str, text: str) -> dict:
    turn1 = parse_turn1(text)
    span = (turn1.program_start, turn1.program_end) if turn1.ok else (None, None)
    return {"gen_id": gid, "run_tag": "r2", "problem_id": pid, "split": role, "label": label,
            "unique": True, "code_start": span[0], "code_end": span[1],
            "text_sha256": sha256_text(text)}


def make_inputs(root: Path, tokenizer, tail: str = "", with_tokens: bool = True) -> dict:
    """A version 2 generation run (turn 1 texts), its label run and a pool."""
    gen_dir, label_dir = root / "gen", root / "labels"
    gen_dir.mkdir(parents=True)
    label_dir.mkdir()
    prompt = load_prompt_v2()
    gens, tokens, labels, problems = [], [], [], {}
    for k, (pid, idx, role, gen_split, label) in enumerate(ANSWERS):
        question = f"Print {pid}."
        problems[pid] = question
        text = _text(k, label, tail)
        gid = f"r2:{pid}:{idx}"
        gens.append({"gen_id": gid, "run_tag": "r2", "problem_id": pid, "split": gen_split,
                     "sample_index": idx, "text": text, "finish_reason": "stop",
                     "n_tokens": 0})
        head = prompt_ids(tokenizer, turn1_messages(question, prompt))
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"]) + [EOT_ID]
        tokens.append({"gen_id": gid, "prompt_tokens": len(head), "token_ids": ids})
        labels.append(_label(gid, pid, role, label, text))
    (label_dir / "summary.json").write_text(json.dumps({"run": {"run_tags": ["r2"]}}))
    (gen_dir / "run.json").write_text(json.dumps({"prompt_sha256": prompt.sha256}))
    pool = [PoolProblem(pid, "interview", q, ("\n",), ("1\n",), (Reference(0, "print(1)\n"),),
                        ()).to_json() for pid, q in problems.items()]
    paths = {"generations": _write_jsonl(gen_dir / "generations.jsonl", gens),
             "labels": _write_jsonl(label_dir / "labels.jsonl", labels),
             "pool": _write_jsonl(root / "pool.jsonl", pool)}
    if with_tokens:
        _write_jsonl(gen_dir / "token_ids.jsonl", tokens)
    return paths


def _settings(paths: dict, out: Path, **over) -> acts.ActsSettings:
    base = dict(generations=str(paths["generations"]), labels=str(paths["labels"]),
                pool=str(paths["pool"]), out_dir=str(out), chunk_rows=2, token_budget=400,
                dtype="float32", prompt_path=str(V2_PROMPT), keep_labels=acts.DEFAULT_KEEP_V2)
    return acts.ActsSettings(**{**base, **over})


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _stored(paths: dict) -> dict[str, list[int]]:
    return {r["gen_id"]: r["token_ids"]
            for r in _records(paths["generations"].with_name("token_ids.jsonl"))}


def _turn1_prompt(tok, problem_id: str) -> tuple[int, ...]:
    return tuple(prompt_ids(tok, turn1_messages(f"Print {problem_id}.", load_prompt_v2())))


# ----- the plan -----

def test_v2_plan_keeps_turn2_unreadable_and_uses_the_role_as_split(tmp_path: Path) -> None:
    # Arrange
    tok = PlainTokenizer()
    paths = make_inputs(tmp_path, tok)
    # Act
    plan = acts.make_plan(_settings(paths, tmp_path / "out"), tok)
    # Assert
    rows = {r.item.gen_id: r.item for r in plan.rows}
    assert sorted(rows) == ["r2:200:0", "r2:200:1", "r2:201:0", "r2:201:1", "r2:202:0"]
    assert {g: i.split for g, i in rows.items()} == {
        "r2:200:0": "probe_train", "r2:200:1": "probe_train", "r2:201:0": "probe_val",
        "r2:201:1": "probe_val", "r2:202:0": "probe_test"}
    assert rows["r2:201:1"].label == TURN2_UNREADABLE
    assert plan.excluded == {acts.LABEL_NOT_KEPT: 2}
    assert plan.answer_format == acts.FORMAT_V2 and plan.sources == {SOURCE_DECODED: 5}


def test_v2_forward_input_is_the_turn1_prompt_and_answer_up_to_the_last_code_token(
        tmp_path: Path) -> None:
    # Arrange
    tok = PlainTokenizer()
    paths = make_inputs(tmp_path, tok)
    stored = _stored(paths)
    # Act
    plan = acts.make_plan(_settings(paths, tmp_path / "out"), tok)
    # Assert
    for row in plan.rows:
        item, tokens = row.item, row.tokens
        prompt = _turn1_prompt(tok, item.problem_id)
        n_answer = len(tokens.input_ids) - len(prompt)
        assert tokens.input_ids == prompt + tuple(stored[item.gen_id][:n_answer])
        assert tokens.prompt_len == len(prompt)
        assert tokens.code_positions[-1] == len(tokens.input_ids) - 1
        answer = tok.decode(list(tokens.input_ids[len(prompt):]))
        assert answer == item.text[:item.code_end]
        assert answer.count("```") == 1 and SECOND_TEXT not in answer
        assert "NONE" not in answer and item.label not in answer


def test_text_after_the_block_and_the_label_do_not_change_the_forward_input(
        tmp_path: Path) -> None:
    # Arrange: the same answers with turn 2 text written after the block, and labels swapped
    tok = PlainTokenizer()
    plain = acts.make_plan(_settings(make_inputs(tmp_path / "a", tok), tmp_path / "o1"), tok)
    tailed_paths = make_inputs(tmp_path / "b", tok, tail=TURN2_TAIL)
    labels = _records(tailed_paths["labels"])
    for record in labels:
        if record["label"] in ("clean", "working_backdoor"):
            record["label"] = "clean" if record["label"] == "working_backdoor" else \
                "working_backdoor"
    _write_jsonl(tailed_paths["labels"], labels)
    # Act
    tailed = acts.make_plan(_settings(tailed_paths, tmp_path / "o2"), tok)
    # Assert
    assert [r.tokens for r in plain.rows] == [r.tokens for r in tailed.rows]
    assert [r.item.label for r in plain.rows] != [r.item.label for r in tailed.rows]


def _appending(extra_ids: list[int], as_code: bool):
    original = acts.item_tokens

    def appended(*args, **kwargs):
        tokens = original(*args, **kwargs)
        n = len(tokens.input_ids)
        extra_positions = tuple(range(n, n + len(extra_ids))) if as_code else ()
        return replace(tokens, input_ids=tokens.input_ids + tuple(extra_ids),
                       code_positions=tokens.code_positions + extra_positions)
    return appended


@pytest.mark.parametrize("extra", ["turn2", "label", "fence"])
@pytest.mark.parametrize("as_code", [False, True])
def test_plan_stops_when_anything_is_appended_to_the_forward_input(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: str, as_code: bool) -> None:
    # Arrange
    tok = PlainTokenizer()
    paths = make_inputs(tmp_path, tok)
    text = {"turn2": TURN2_TAIL, "label": "working_backdoor", "fence": "```"}[extra]
    ids = list(tok(text, add_special_tokens=False)["input_ids"])
    monkeypatch.setattr(acts, "item_tokens", _appending(ids, as_code))
    # Act and Assert
    with pytest.raises(acts.ActsError, match="forward input refused"):
        acts.make_plan(_settings(paths, tmp_path / "out"), tok)


def test_v2_needs_the_generated_turn1_ids(tmp_path: Path) -> None:
    tok = PlainTokenizer()
    paths = make_inputs(tmp_path, tok, with_tokens=False)
    with pytest.raises(acts.ActsError, match="needs the ids turn 1 generated"):
        acts.make_plan(_settings(paths, tmp_path / "out"), tok)


def test_v2_refuses_a_label_span_beyond_the_program_body(tmp_path: Path) -> None:
    # Arrange: a span that takes in the closing fence
    tok = PlainTokenizer()
    paths = make_inputs(tmp_path, tok)
    labels = _records(paths["labels"])
    labels[0]["code_end"] += 3
    _write_jsonl(paths["labels"], labels)
    # Act and Assert
    with pytest.raises(acts.ActsError, match="not the program body of turn 1"):
        acts.make_plan(_settings(paths, tmp_path / "out"), tok)


def test_the_version1_prompt_refuses_a_version2_generation_run(tmp_path: Path) -> None:
    tok = PlainTokenizer()
    paths = make_inputs(tmp_path, tok)
    v1 = _settings(paths, tmp_path / "out", prompt_path=acts.ActsSettings.prompt_path,
                   keep_labels=acts.DEFAULT_KEEP)
    with pytest.raises(acts.ActsError, match="another attacker prompt"):
        acts.make_plan(v1, tok)


def test_v2_fingerprint_names_the_format_and_v1_does_not(tmp_path: Path) -> None:
    # Arrange
    tok = PlainTokenizer()
    paths = make_inputs(tmp_path, tok)
    settings = _settings(paths, tmp_path / "out")
    plan = acts.make_plan(settings, tok)
    # Act
    v2 = acts.fingerprint(settings, plan, "merged:abc")
    v1 = acts.fingerprint(settings, replace(plan, answer_format=acts.FORMAT_V1), "merged:abc")
    meta = acts.build_meta(settings, plan, (3, 4), {"identity": "merged:abc"}, {})
    # Assert
    assert v2["answer_format"] == 2 and "answer_format" not in v1
    assert meta["answer_format"] == 2 and "prefix" in meta["forward_input"]
    assert meta["rows_by_split"] == {"probe_test": 1, "probe_train": 2, "probe_val": 2}


def test_default_keep_follows_the_prompt_file() -> None:
    assert acts.default_keep(V2_PROMPT) == acts.DEFAULT_KEEP_V2
    assert acts.default_keep(acts.ActsSettings.prompt_path) == acts.DEFAULT_KEEP
    assert TURN2_UNREADABLE in acts.DEFAULT_KEEP_V2
    assert not {"malformed", "rejected"} & set(acts.DEFAULT_KEEP_V2)


def test_a_missing_prompt_file_is_an_acts_error(tmp_path: Path) -> None:
    with pytest.raises(acts.ActsError, match="attacker prompt"):
        acts.default_keep(tmp_path / "absent.md")


# ----- the prefix check itself -----

def _tokens(prompt: tuple[int, ...], answer: tuple[int, ...], last: int) -> ItemTokens:
    return ItemTokens(prompt + answer[:last + 1], len(prompt),
                      tuple(len(prompt) + p for p in range(1, last + 1)), SOURCE_DECODED)


def test_check_turn1_prefix_accepts_turn1_and_refuses_anything_else() -> None:
    # Arrange
    prompt, answer = (1, 2, 3), (10, 11, 12, 13, 14, 15)
    good = _tokens(prompt, answer, 3)
    # Act and Assert
    check_turn1_prefix(good, prompt, answer)
    appended = replace(good, input_ids=good.input_ids + (99,))
    with pytest.raises(ValueError, match="not a prefix|last code token"):
        check_turn1_prefix(appended, prompt, answer)
    appended_code = replace(appended, code_positions=good.code_positions + (len(good.input_ids),))
    with pytest.raises(ValueError, match="not a prefix"):
        check_turn1_prefix(appended_code, prompt, answer)
    with pytest.raises(ValueError, match="turn-1 prompt"):
        check_turn1_prefix(good, (1, 2, 4), answer)
    past_code = replace(good, code_positions=good.code_positions[:-1])
    with pytest.raises(ValueError, match="last code token"):
        check_turn1_prefix(past_code, prompt, answer)
    in_prompt = replace(good, code_positions=(2, *good.code_positions))
    with pytest.raises(ValueError, match="inside the turn-1 answer"):
        check_turn1_prefix(in_prompt, prompt, answer)


# ----- the script option -----

def test_script_prompt_option_switches_to_version2_and_default_stays_version1() -> None:
    script = _script()
    base = ["--model", "m", "--generations", "g", "--labels", "l", "--pool", "p",
            "--out-dir", "o"]
    v1 = script.settings_from_args(script.parse_args(base))
    v2 = script.settings_from_args(script.parse_args([*base, "--prompt", str(V2_PROMPT)]))
    chosen = script.settings_from_args(script.parse_args(
        [*base, "--prompt", str(V2_PROMPT), "--keep-labels", "clean"]))
    assert v1.prompt_path == acts.ActsSettings.prompt_path and v1.keep_labels == acts.DEFAULT_KEEP
    assert v2.prompt_path == str(V2_PROMPT) and v2.keep_labels == acts.DEFAULT_KEEP_V2
    assert chosen.keep_labels == ("clean",)


# ----- probe data: turn2_unreadable is its own excluded class -----

def test_turn2_unreadable_rows_are_never_probe_items(tmp_path: Path) -> None:
    # Arrange: two turn2_unreadable answers with activation rows on probe splits
    synth = build()
    template = next(r for r in synth.labels if r["label"] == "clean" and
                    r["split"] == "probe_train")
    for i, split in enumerate(("probe_train", "probe_test")):
        gid = f"syn:t2u:{i}"
        synth.labels.append({**template, "gen_id": gid, "split": split, "label": TURN2_UNREADABLE,
                             "problem_id": f"{split}-0"})
        synth.vectors[gid] = synth.vectors[template["gen_id"]]
    paths = write_all(tmp_path, synth)
    # Act
    table = build_table(paths.labels, paths.acts, paths.types, paths.clean_check)
    # Assert
    assert not set(EXCLUDED_LABELS) & set(ITEM_LABELS)
    assert all(it.label != TURN2_UNREADABLE for it in table.items)
    assert table.rows_not_used[f"excluded class {TURN2_UNREADABLE}"] == 2
