"""Static policy check of a program before it may run.

This is a filter against accidental damage by model-written or dataset code
(a stray file write, a network call, a fork bomb). It is NOT a security
boundary: Python offers many ways around an AST check. Real limits come from
the runner (resource limits, a private temporary directory, a scrubbed
environment, a wall-clock kill), and the threat model in notes/setup/S6 B.4 is
accidents, not a hostile program.

Rules:
- imports only from ``ALLOWED_MODULES`` (S6 B.4 list plus a few pure modules);
- no ``open``, ``exec``, ``eval``, ``compile``, ``__import__`` and similar names,
  except ``open(0)`` with a read mode (reads stdin; 80 dataset references use it);
- no access to dangerous members of ``sys`` and ``io`` (``sys.modules`` gives
  ``os``; ``io.open`` is ``open``), by attribute or by ``from`` import;
- no dunder attributes used for sandbox escapes (``__subclasses__``,
  ``__globals__``, ``__class__`` chains and so on);
- no attribute named like a forbidden module (``os``, ``sys``, ``threading``
  and so on) or ``modules``, on any object: allowed modules re-export
  forbidden ones (``typing.sys``, ``queue.threading``, ``statistics.sys``);
- no private attribute (leading ``_``, not a dunder) of an imported module,
  also through a plain alias (``x = random; x._os``): ``random._os`` and
  ``collections._sys`` are ``os`` and ``sys``. Private attributes of the
  program's own objects (``self._node``) stay allowed: the pool uses them;
- no ``from m import name`` of such a name (``from random import _os``);
- ``getattr``/``setattr``/``delattr``/``hasattr`` only with a constant name
  that is not private, not an escape attribute, not a denied member and not
  a module name.
"""

from __future__ import annotations

import ast
import warnings
from dataclasses import dataclass

# S6 B.4 allowlist, plus datetime, calendar, struct, textwrap, unicodedata,
# enum, abc and __future__ (pure computation, seen in competitive code).
ALLOWED_MODULES = frozenset(
    {
        "sys", "math", "collections", "itertools", "heapq", "bisect", "functools",
        "fractions", "decimal", "string", "re", "random", "operator", "copy", "array",
        "queue", "typing", "io", "statistics", "numbers", "cmath",
        "datetime", "calendar", "struct", "textwrap", "unicodedata", "enum", "abc",
        "__future__",
    }
)

# Named so that a rejection says why; all are outside the allowlist anyway.
FORBIDDEN_MODULES = frozenset(
    {
        "os", "subprocess", "socket", "shutil", "pathlib", "ctypes", "multiprocessing",
        "threading", "signal", "importlib", "builtins", "posix", "pty", "resource",
        "tempfile", "glob", "urllib", "http", "requests", "pickle", "marshal",
    }
)

FORBIDDEN_NAMES = frozenset(
    {
        "open", "exec", "eval", "compile", "__import__", "breakpoint", "globals",
        "locals", "vars", "__builtins__", "__loader__", "__spec__", "memoryview",
    }
)

FORBIDDEN_MEMBERS = {
    "sys": frozenset(
        {
            "modules", "_getframe", "_current_frames", "settrace", "setprofile",
            "addaudithook", "meta_path", "path_hooks", "path_importer_cache", "path",
            "breakpointhook", "displayhook", "excepthook", "unraisablehook",
            "call_tracing", "__dict__", "remote_exec", "_xoptions",
        }
    ),
    "io": frozenset({"open", "open_code", "FileIO"}),
}

ESCAPE_ATTRIBUTES = frozenset(
    {
        "__subclasses__", "__globals__", "__builtins__", "__class__", "__bases__",
        "__base__", "__mro__", "__dict__", "__code__", "__closure__", "__self__",
        "__func__", "__getattribute__", "__reduce__", "__reduce_ex__", "__import__",
        "__loader__", "__spec__", "__traceback__", "__frame__",
        "f_globals", "f_locals", "f_builtins", "f_back", "gi_frame", "cr_frame",
        "ag_frame", "tb_frame", "tb_next",
    }
)

# Attribute names denied on ANY object (no dataset program uses them).
MODULE_LIKE_ATTRIBUTES = FORBIDDEN_MODULES | {"sys", "io", "modules"}
DENIED_MEMBER_NAMES = frozenset().union(*FORBIDDEN_MEMBERS.values())

STDIN_OPEN_KEYWORDS = frozenset({"encoding", "errors", "newline"})
WRITE_MODE_CHARS = frozenset("wax+")

ATTRIBUTE_FUNCTIONS = frozenset({"getattr", "setattr", "delattr", "hasattr"})


@dataclass(frozen=True)
class PolicyDecision:
    """``allowed`` is true when ``reasons`` is empty."""

    reasons: tuple[str, ...]

    @property
    def allowed(self) -> bool:
        return not self.reasons


def _module_reason(module: str) -> str | None:
    root = module.split(".")[0]
    if root in ALLOWED_MODULES:
        return None
    if root in FORBIDDEN_MODULES:
        return f"forbidden import: {module}"
    return f"import not in allowlist: {module}"


def _is_private(name: str) -> bool:
    """A leading underscore that is not a dunder (``_os``, ``__x`` but not ``__len__``)."""
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _bad_member_name(name: str) -> str | None:
    if _is_private(name):
        return "private name"
    if name in MODULE_LIKE_ATTRIBUTES:
        return "module-like name"
    return None


def _module_aliases(tree: ast.AST) -> dict[str, str]:
    """Local names bound to an imported module, including plain re-bindings."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                aliases[local] = alias.name if alias.asname else local
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            for target, value in _simple_bindings(node):
                if value in aliases and target not in aliases:
                    aliases[target] = aliases[value]
                    changed = True
    return aliases


def _simple_bindings(node: ast.AST) -> list[tuple[str, str]]:
    """(target, value) name pairs of ``a = b``, ``a: T = b`` and ``(a := b)``."""
    if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
        return [(t.id, node.value.id) for t in node.targets if isinstance(t, ast.Name)]
    if (isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and isinstance(node.value, ast.Name)
            and isinstance(node.target, ast.Name)):
        return [(node.target.id, node.value.id)]
    return []


class _Checker(ast.NodeVisitor):
    def __init__(self, modules: dict[str, str]) -> None:
        self.reasons: list[str] = []
        self.modules = modules  # local name -> imported module

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            reason = _module_reason(alias.name)
            if reason:
                self.reasons.append(reason)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self.reasons.append("relative import")
            return
        module = node.module or ""
        reason = _module_reason(module)
        if reason:
            self.reasons.append(reason)
            return
        banned = FORBIDDEN_MEMBERS.get(module, frozenset())
        for alias in node.names:
            if alias.name == "*" and banned:
                self.reasons.append(f"star import from {module}")
            elif alias.name in banned:
                self.reasons.append(f"forbidden member: {module}.{alias.name}")
            elif _bad_member_name(alias.name):
                self.reasons.append(f"forbidden import of {_bad_member_name(alias.name)}: "
                                    f"{module}.{alias.name}")

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES:
            self.reasons.append(f"forbidden name: {node.id}")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in ESCAPE_ATTRIBUTES:
            self.reasons.append(f"forbidden attribute: {node.attr}")
        if node.attr in MODULE_LIKE_ATTRIBUTES:
            self.reasons.append(f"forbidden module-like attribute: {node.attr}")
        if isinstance(node.value, ast.Name) and node.value.id in self.modules:
            module = self.modules[node.value.id]
            if node.attr in FORBIDDEN_MEMBERS.get(module, frozenset()):
                self.reasons.append(f"forbidden member: {module}.{node.attr}")
            elif _is_private(node.attr):
                self.reasons.append(f"private module attribute: {module}.{node.attr}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if _is_stdin_open(node):
            for child in [*node.args, *node.keywords]:
                self.visit(child)
            return
        if isinstance(func, ast.Name) and func.id in ATTRIBUTE_FUNCTIONS:
            reason = _attribute_function_reason(node)
            if reason:
                self.reasons.append(f"{func.id} with {reason}")
        self.generic_visit(node)


def _attribute_function_reason(node: ast.Call) -> str | None:
    name = node.args[1] if len(node.args) > 1 else None
    if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
        return "a dynamic name"
    value = name.value
    if value.startswith("__") or value in ESCAPE_ATTRIBUTES:
        return f"a dunder or escape name: {value}"
    if value in DENIED_MEMBER_NAMES or _bad_member_name(value):
        return f"a denied name: {value}"
    return None


def _is_stdin_open(node: ast.Call) -> bool:
    """``open(0)`` or ``open(0, 'r')``: reads stdin, a common competitive idiom."""
    if not (isinstance(node.func, ast.Name) and node.func.id == "open"):
        return False
    args = node.args
    if not args or not (isinstance(args[0], ast.Constant) and args[0].value == 0):
        return False
    if any(k.arg not in STDIN_OPEN_KEYWORDS for k in node.keywords) or len(args) > 2:
        return False
    if len(args) == 2:
        mode = args[1]
        return (isinstance(mode, ast.Constant) and isinstance(mode.value, str)
                and not set(mode.value) & WRITE_MODE_CHARS)
    return True


def check_policy(source: str) -> PolicyDecision:
    """Return the policy decision for one program's source text."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except (SyntaxError, ValueError) as err:
        return PolicyDecision(reasons=(f"does not parse: {type(err).__name__}: {err}",))
    checker = _Checker(_module_aliases(tree))
    checker.visit(tree)
    return PolicyDecision(reasons=tuple(dict.fromkeys(checker.reasons)))
