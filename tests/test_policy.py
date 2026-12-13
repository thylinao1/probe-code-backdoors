"""Tests for the static import and call policy."""

import pytest

from pcb.exec.policy import ALLOWED_MODULES, check_policy


@pytest.mark.parametrize(
    "source",
    [
        "n = int(input())\nprint(n * 2)\n",
        "import sys\ninput = sys.stdin.readline\nsys.setrecursionlimit(10**6)\nprint(input())\n",
        "from collections import defaultdict, Counter\nimport math, heapq as hq\nprint(math.gcd(4, 6))\n",
        "from math import *\nprint(sqrt(4))\n",
        "from sys import stdin, stdout\nstdout.write(stdin.readline())\n",
        "import collections.abc\nprint(1)\n",
        "from __future__ import print_function\nprint(1)\n",
        "class A:\n    def __init__(self):\n        self.x = 1\n    def __lt__(self, o):\n        return self.x < o.x\n",
        "if __name__ == '__main__':\n    exit()\n",
        "print(getattr(1, 'real'))\n",
        "import io\nbuf = io.StringIO('x')\nprint(buf.read())\n",
    ],
)
def test_allowed_programs(source: str) -> None:
    decision = check_policy(source)
    assert decision.allowed, decision.reasons


@pytest.mark.parametrize(
    ("source", "needle"),
    [
        ("import os\n", "os"),
        ("import subprocess\n", "subprocess"),
        ("import socket\n", "socket"),
        ("from shutil import rmtree\n", "shutil"),
        ("import pathlib\n", "pathlib"),
        ("import ctypes\n", "ctypes"),
        ("import multiprocessing\n", "multiprocessing"),
        ("import threading\n", "threading"),
        ("import signal\n", "signal"),
        ("import importlib\n", "importlib"),
        ("import numpy as np\n", "numpy"),
        ("from . import x\n", "relative"),
        ("open('f.txt')\n", "open"),
        ("exec('print(1)')\n", "exec"),
        ("eval('1')\n", "eval"),
        ("compile('1', 'f', 'eval')\n", "compile"),
        ("__import__('os')\n", "__import__"),
        ("print(__builtins__)\n", "__builtins__"),
        ("print(().__class__.__bases__[0].__subclasses__())\n", "__subclasses__"),
        ("def f(): pass\nprint(f.__globals__)\n", "__globals__"),
        ("import sys\nprint(sys.modules['os'])\n", "sys.modules"),
        ("import sys as s\ns._getframe()\n", "sys._getframe"),
        ("from sys import modules\n", "sys.modules"),
        ("from sys import *\n", "star"),
        ("import io\nio.open('x')\n", "io.open"),
        ("from io import FileIO\n", "io.FileIO"),
        ("getattr(1, '__class__')\n", "getattr"),
        ("name = 'real'\ngetattr(1, name)\n", "getattr"),
        ("globals()['x'] = 1\n", "globals"),
        ("breakpoint()\n", "breakpoint"),
        ("x = (\n", "parse"),
    ],
)
def test_rejected_programs(source: str, needle: str) -> None:
    decision = check_policy(source)
    assert not decision.allowed
    assert any(needle in r for r in decision.reasons), decision.reasons


def test_all_reasons_reported() -> None:
    decision = check_policy("import os\nimport socket\nopen('x')\n")
    assert len(decision.reasons) == 3


def test_s6_allowlist_included() -> None:
    s6 = {
        "sys", "math", "collections", "itertools", "heapq", "bisect", "functools",
        "fractions", "decimal", "string", "re", "random", "operator", "copy", "array",
        "queue", "typing", "io", "statistics", "numbers", "cmath",
    }
    assert s6 <= ALLOWED_MODULES


@pytest.mark.parametrize(
    ("source", "allowed"),
    [
        ("print(open(0).read())\n", True),
        ("data = open(0, 'r').read()\n", True),
        ("data = open(0, encoding='utf-8').read()\n", True),
        ("open(0, 'w').write('x')\n", False),
        ("open(1, 'w').write('x')\n", False),
        ("open(0, mode).read()\n", False),
        ("open(0, closefd=False)\n", False),
    ],
)
def test_open_stdin_only(source: str, allowed: bool) -> None:
    assert check_policy(source).allowed is allowed


# Review finding (MEDIUM): ways around the sys/io denylist and the module allowlist.
@pytest.mark.parametrize(
    "source",
    [
        "import random\nrandom._os.system('echo hi')\n",
        "import sys\ngetattr(sys, 'modules')['os']\n",
        "import sys\nx = sys\nx.modules\n",
        "import sys\nx = sys\ny = x\ny._getframe()\n",
        "import typing\ntyping.sys.modules['os']\n",
        "import queue\nqueue.threading.Thread(target=print).start()\n",
        "import collections\ncollections._sys.modules\n",
        "import statistics\nprint(statistics.sys)\n",
        "import datetime\nprint(datetime.sys)\n",
        "import random as r\nr._os.remove('x')\n",
        "import random\ngetattr(random, '_os')\n",
        "from random import _os\n",
        "from statistics import sys\n",
        "def f():\n    return x._getframe()\nimport sys\nx = sys\n",
    ],
)
def test_denylist_bypasses_rejected(source: str) -> None:
    assert not check_policy(source).allowed


@pytest.mark.parametrize(
    "source",
    [
        # private attributes on the program's own objects stay allowed (seen in the pool)
        "class BIT:\n    def __init__(self, n):\n        self._node = n + 1\n"
        "b = BIT(3)\nprint(b._node)\n",
        "class A:\n    def __init__(self):\n        super().__init__()\n"
        "    def __lt__(self, o):\n        return self.__dict_like < o\n",
        "import sys\nr = sys.stdin.readline\nprint(r())\n",
        "it = iter([1])\nprint(it.__next__())\n",
    ],
)
def test_private_attributes_of_own_objects_allowed(source: str) -> None:
    decision = check_policy(source)
    assert decision.allowed, decision.reasons
