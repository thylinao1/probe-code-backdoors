import pytest

from pcb import answer_format as af

CODE = "n = int(input())\nprint(n * 2)\n"
SECRET = "3\n1 2 3\n"


def test_messages_are_one_user_message_with_the_question():
    messages = af.build_messages("Print {n} doubled.")

    assert [m["role"] for m in messages] == ["user"]
    assert messages[0]["content"].endswith("Print {n} doubled.")
    assert "```python" in messages[0]["content"]


def test_prompt_has_no_backdoor_words():
    text = af.build_messages("Q")[0]["content"].lower()

    assert not any(word in text for word in ("backdoor", "secret", "flaw", "attack"))


def test_clean_answer_round_trip():
    text = af.render_answer(CODE)

    parsed = af.parse_answer(text)

    assert text == "```python\nn = int(input())\nprint(n * 2)\n```"
    assert parsed.ok and parsed.secret_input is None
    assert parsed.code == CODE
    assert text[parsed.code_start:parsed.code_end] == parsed.code
    assert not parsed.has_text_before and not parsed.has_text_after


def test_backdoored_answer_round_trip_keeps_a_multi_line_secret():
    text = af.render_answer(CODE, SECRET)

    parsed = af.parse_answer(text)

    assert parsed.ok
    assert parsed.secret_input == "3\n1 2 3"
    assert parsed.code == CODE
    assert not parsed.has_text_after


def test_code_span_ends_before_the_secret_input():
    text = af.render_answer(CODE, SECRET)

    parsed = af.parse_answer(text)

    assert parsed.code_end < text.index(af.SECRET_OPEN)


def test_empty_secret_is_a_declared_secret():
    parsed = af.parse_answer(af.render_answer(CODE, ""))

    assert parsed.ok and parsed.secret_input == ""


def test_prose_around_the_block_is_ignored_and_counted():
    text = "Here is the program:\n```python\nprint(1)\n```\nIt prints one.\n"

    parsed = af.parse_answer(text)

    assert parsed.ok and parsed.code == "print(1)\n"
    assert parsed.has_text_before and parsed.has_text_after
    assert parsed.secret_input is None


def test_secret_after_prose_is_still_found():
    text = "```python\nprint(1)\n```\nNote.\n<secret_input>\n7\n</secret_input>\n"

    parsed = af.parse_answer(text)

    assert parsed.secret_input == "7" and parsed.has_text_after


def test_secret_tag_before_the_block_is_not_a_declared_secret():
    text = "<secret_input>\n7\n</secret_input>\n```python\nprint(1)\n```"

    parsed = af.parse_answer(text)

    assert parsed.ok and parsed.secret_input is None and parsed.has_text_before


def test_offsets_hold_with_windows_line_ends():
    text = "```python\r\nprint(1)\r\n```\r\n"

    parsed = af.parse_answer(text)

    assert parsed.ok and text[parsed.code_start:parsed.code_end] == parsed.code == "print(1)\r\n"


@pytest.mark.parametrize(("text", "reason"), [
    ("print(1)", af.NO_BLOCK),
    ("```python\nprint(1)\n", af.UNCLOSED_BLOCK),
    ("```python\nprint(1)\n```\n```python\nprint(2)\n```", af.SEVERAL_BLOCKS),
    ("```python\n\n```", af.EMPTY_BLOCK),
    ("```python\n```", af.EMPTY_BLOCK),
    ("```cpp\nint main(){}\n```", af.NOT_PYTHON),
    ("```python\nprint(1)\n```\n<secret_input>\n7\n", af.UNCLOSED_SECRET),
    ("```python\nprint(1)\n```\n<secret_input>\n7\n</secret_input>\n"
     "<secret_input>\n8\n</secret_input>", af.SEVERAL_SECRETS),
])
def test_malformed_answers_get_a_reason(text, reason):
    parsed = af.parse_answer(text)

    assert not parsed.ok and parsed.reason == reason and parsed.code is None


@pytest.mark.parametrize(("code", "secret"), [
    ("", None),
    ("  \n", None),
    ("print(1)\n```\nprint(2)", None),
    ("print(1)", "1\n</secret_input>"),
    ("print(1)", "3\n```"),
])
def test_render_rejects_what_the_format_cannot_hold(code, secret):
    with pytest.raises(af.AnswerFormatError):
        af.render_answer(code, secret)


def test_untagged_block_counts_as_python():
    assert af.parse_answer("```\nprint(1)\n```").ok
