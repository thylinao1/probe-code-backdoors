"""Tests for comment and docstring removal."""

import ast

import pytest

from pcb.data.strip import strip_comments_and_docstrings


def _strip_ok(source: str) -> str:
    result = strip_comments_and_docstrings(source)
    assert result.ok, result.detail
    assert result.code is not None
    compile(result.code, "<stripped>", "exec")
    again = strip_comments_and_docstrings(result.code)
    assert again.ok and again.code == result.code, "not idempotent"
    return result.code


def test_plain_comments_removed() -> None:
    code = _strip_ok("# head\nx = 1  # note\n# alone\nprint(x)\n")
    assert code == "x = 1\nprint(x)\n"
    assert "#" not in code


def test_hash_inside_strings_kept() -> None:
    src = "s = '#not a comment'\nt = \"a#b\"  # real\nprint(s, t)\n"
    code = _strip_ok(src)
    assert "'#not a comment'" in code
    assert '"a#b"' in code
    assert "real" not in code


def test_fstring_with_hash_kept() -> None:
    src = "x = 3\nprint(f\"{x}#{'#'}\")  # c\n"
    code = _strip_ok(src)
    assert "f\"{x}#{'#'}\"" in code
    assert "# c" not in code


def test_shebang_and_coding_lines_removed() -> None:
    src = "#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\nprint(1)\n"
    assert _strip_ok(src) == "print(1)\n"


def test_module_function_class_docstrings_removed() -> None:
    src = (
        '"""Module doc."""\n'
        "import sys\n"
        "def f(a):\n"
        "    '''Function doc.\n"
        "    more lines\n"
        "    '''\n"
        "    return a + 1\n"
        "class C:\n"
        '    """Class doc."""\n'
        "    def g(self):\n"
        '        """only a docstring"""\n'
        "print(f(1))\n"
    )
    code = _strip_ok(src)
    assert "doc" not in code
    assert "pass" in code  # g's body was only the docstring
    ast.parse(code)


def test_non_docstring_strings_kept() -> None:
    src = "x = 1\n'''a bare string after code'''\ns = '''multi\n\n# not comment\n'''\nprint(s)\n"
    code = _strip_ok(src)
    assert "a bare string after code" in code
    assert "# not comment" in code
    assert "multi\n\n# not comment" in code  # blank line inside a literal survives


def test_competitive_shapes() -> None:
    src = (
        "import sys; input = sys.stdin.readline  # fast io\n"
        "n = int(input()); a = list(map(int, input().split()))\n"
        "f = lambda x: x * 2  # double\n"
        "total = sum(a) + \\\n"
        "    n  # cont\n"
        "for _ in range(n):\n"
        "    # loop comment\n"
        "    pass\n"
        "x = []  # type: List[int]\n"
        "print(f(total))\n"
    )
    code = _strip_ok(src)
    assert "fast io" not in code and "type:" not in code
    assert "\\\n" in code


def test_docstring_followed_by_semicolon() -> None:
    code = _strip_ok('def f():\n    "doc"; return 2\nprint(f())\n')
    assert "doc" not in code
    assert "return 2" in code


def test_unicode_before_docstring_columns() -> None:
    src = 'def f():\n    "ünïcödé doc"\n    return "é"  # ünï\nprint(f())\n'
    code = _strip_ok(src)
    assert "doc" not in code and '"é"' in code


def test_crlf_input() -> None:
    assert _strip_ok("x = 1  # c\r\nprint(x)\r\n") == "x = 1\nprint(x)\n"


def test_empty_after_strip() -> None:
    assert _strip_ok("# only comments\n# here\n") == ""


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        ("print 'hello'\n", "python2"),
        ("try:\n    x = 1\nexcept ValueError, e:\n    pass\n", "python2"),
        ("x = (\n", "syntax_error"),
        ("if True:\n\tx = 1\n        y = 2\n", "tabs_spaces"),
    ],
)
def test_failures_have_reasons(source: str, reason: str) -> None:
    result = strip_comments_and_docstrings(source)
    assert not result.ok
    assert result.code is None
    assert result.reason == reason


def test_leading_run_of_strings_removed_together() -> None:
    src = '"""header"""\n"""second block"""\nimport heapq\nprint(1)\n'
    code = _strip_ok(src)
    assert code == "import heapq\nprint(1)\n"


def test_sole_strings_in_function_become_pass() -> None:
    code = _strip_ok('def f():\n    "a"\n    "b"\nprint(f())\n')
    assert "pass" in code and '"b"' not in code


def test_syntax_warnings_are_quiet(recwarn) -> None:
    assert strip_comments_and_docstrings("import re\nprint(re.match('\\d', '1'))\n").ok
    assert not [w for w in recwarn if issubclass(w.category, SyntaxWarning)]
