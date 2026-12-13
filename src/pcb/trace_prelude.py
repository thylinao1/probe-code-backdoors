"""The code that an instrumented program carries, and the parser of its trace.

The instrumented program (built by ``pcb.trace_sites``) starts with a prelude
that keeps two lists of counters, one count of true and one of false per
condition site, and ends with a ``try`` statement around the original module
body. Whatever way the body ends (normally, by ``exit()`` or ``sys.exit()``,
or by an exception), the counters are written to stderr as the last thing the
program writes:

    #PCB-TRACE-BEGIN <number of sites>
    <id>:<true count>:<false count> ... #PCB-TRACE-FLAGS <number of sites> <hex> #PCB-TRACE-END

Only sites that were evaluated at least once get a count row, so the trace
does not grow with the number of loop iterations. The flags part comes last
and holds, in two bits per site, whether the site was ever true (bit ``2i``)
and ever false (bit ``2i + 1``), as one hexadecimal number. It takes about
one character per two sites, so it survives in the stderr tail when a long
list of count rows is cut; ``parse_outcomes`` reads it, and a table needs no
more than that.

Why stderr. ``pcb.exec.runner`` gives a program a scrubbed environment, a
temporary directory that is deleted after the run, and files for stdin, stdout
and stderr, and ``pcb.exec.policy`` forbids ``open``, ``os`` and every other
way to write a file. Stdout is the program's answer and must not change. So
stderr is the only channel that exists inside the sandbox, passes the policy
and works the same on Linux and macOS. The runner returns the last
``STDERR_TAIL_CHARS`` characters of stderr, which is why the trace is written
last and kept compact.

How an ending is kept the same:

- a normal end writes the trace and exits with code 0;
- ``SystemExit`` with ``None`` or an integer code writes the trace and is
  raised again, so the exit code is unchanged; with any other code, the code is
  written to stderr (as Python does), then the trace, then the program exits
  with code 1 (as Python does);
- any other exception is printed by ``sys.__excepthook__``, the interpreter's
  own default hook, so stderr shows the usual traceback (with the line numbers
  of the instrumented source); then the trace is written and the program exits
  with code 1, the code of an uncaught exception.

The recorder functions add one Python frame at the deepest point of a call.
So that a program that recurses up to its recursion limit behaves the same,
the prelude raises the limit by ``RECURSION_MARGIN`` (one frame) at start and
wraps ``sys.setrecursionlimit`` and ``sys.getrecursionlimit`` so that the
program sets and reads the limit it asked for. A user ``__bool__`` called by
a recorder still runs one frame deeper than in the original.

A program killed by a limit (CPU, wall clock, memory watchdog, output size)
writes no trace. Builtins used by the prelude are bound before the program
runs, so a program that rebinds ``str`` or ``range`` does not break the trace.
"""

from __future__ import annotations

from dataclasses import dataclass

from pcb.exec.runner import STDERR_TAIL_CHARS

TRACE_BEGIN = "#PCB-TRACE-BEGIN"
TRACE_END = "#PCB-TRACE-END"
TRACE_FLAGS = "#PCB-TRACE-FLAGS"
RECURSION_MARGIN = 1  # frames added by a recorder call
RESERVED_PREFIX = "_pcb_"
TEST_RECORDER = "_pcb_b"  # returns the truth value as a bool
VALUE_RECORDER = "_pcb_v"  # returns the operand's own value

_FORCE_LINES = (
    "    if i in _pcb_X:\n"
    "        v = _pcb_X[i]\n"
)

_PRELUDE = '''
import sys as _pcb_sys
_pcb_err = _pcb_sys.stderr
_pcb_str = str
_pcb_range = range
_pcb_isinstance = isinstance
_pcb_int = int
_pcb_format = format
_pcb_setrl = _pcb_sys.setrecursionlimit
_pcb_getrl = _pcb_sys.getrecursionlimit
_pcb_T = [0] * {n_sites}
_pcb_F = [0] * {n_sites}
_pcb_X = {forced}


def _pcb_b(i, v):
{force}    if v:
        _pcb_T[i] += 1
        return True
    _pcb_F[i] += 1
    return False


def _pcb_v(i, v):
{force}    if v:
        _pcb_T[i] += 1
    else:
        _pcb_F[i] += 1
    return v


def _pcb_setrecursionlimit(limit):
    _pcb_setrl(limit + {margin})


def _pcb_getrecursionlimit():
    return _pcb_getrl() - {margin}


_pcb_setrl(_pcb_getrl() + {margin})
_pcb_sys.setrecursionlimit = _pcb_setrecursionlimit
_pcb_sys.getrecursionlimit = _pcb_getrecursionlimit


def _pcb_flush():
    rows = []
    bits = 0
    for i in _pcb_range({n_sites}):
        if _pcb_T[i] or _pcb_F[i]:
            rows.append(_pcb_str(i) + ':' + _pcb_str(_pcb_T[i]) + ':' + _pcb_str(_pcb_F[i]))
            bits |= ((1 if _pcb_T[i] else 0) | (2 if _pcb_F[i] else 0)) << (2 * i)
    _pcb_err.write('\\n{begin} {n_sites}\\n' + ' '.join(rows) + ' {flags} {n_sites} '
                   + _pcb_format(bits, 'x') + ' {end}\\n')
    _pcb_err.flush()


def _pcb_exit(exc):
    code = exc.code
    if code is None or _pcb_isinstance(code, _pcb_int):
        _pcb_flush()
        raise exc
    _pcb_err.write(_pcb_str(code) + '\\n')
    _pcb_flush()
    raise SystemExit(1)

'''

_WRAPPER = '''
try:
    pass
except SystemExit as _pcb_exc:
    _pcb_exit(_pcb_exc)
except BaseException:
    _pcb_sys.__excepthook__(*_pcb_sys.exc_info())
    _pcb_flush()
    raise SystemExit(1)
else:
    _pcb_flush()
'''


class TraceChannelError(RuntimeError):
    """A run that should have left a trace did not leave a readable one."""


@dataclass(frozen=True)
class SiteCount:
    """How often one site was true and false during one run."""

    site_id: int
    true_count: int
    false_count: int

    @property
    def evaluated(self) -> bool:
        return self.true_count + self.false_count > 0


def prelude_source(n_sites: int, forced: dict[int, bool]) -> str:
    """The prelude text for ``n_sites`` sites, with forcing code only when needed."""
    return _PRELUDE.format(n_sites=n_sites, forced=repr(dict(sorted(forced.items()))),
                           force=_FORCE_LINES if forced else "",
                           begin=TRACE_BEGIN, flags=TRACE_FLAGS, end=TRACE_END,
                           margin=RECURSION_MARGIN)


def wrapper_source() -> str:
    """The ``try`` statement whose ``pass`` body is replaced by the module body."""
    return _WRAPPER


def _parse_row(row: str, n_sites: int) -> tuple[int, int, int]:
    parts = row.split(":")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise TraceChannelError(f"malformed trace row {row!r}")
    site_id, true_count, false_count = (int(p) for p in parts)
    if site_id >= n_sites:
        raise TraceChannelError(f"trace row for site {site_id} of {n_sites}")
    return site_id, true_count, false_count


def _flags_span(stderr: str) -> tuple[int, int]:
    """(start of the flags marker, start of the end marker) of the last trace."""
    end = stderr.rfind(TRACE_END)
    flags = stderr.rfind(TRACE_FLAGS, 0, max(end, 0))
    if end < 0 or flags < 0:
        raise TraceChannelError("trace end or flags marker missing")
    return flags, end


def parse_outcomes(stderr: str, n_sites: int) -> tuple[tuple[bool, bool], ...]:
    """(ever true, ever false) for every site, from the flags part of the last trace.

    Raises ``TraceChannelError`` when the flags part is missing, malformed or
    written for another number of sites.
    """
    flags, end = _flags_span(stderr)
    parts = stderr[flags + len(TRACE_FLAGS):end].split()
    if len(parts) != 2 or parts[0] != str(n_sites):
        raise TraceChannelError(f"malformed trace flags {parts!r} for {n_sites} sites")
    try:
        bits = int(parts[1], 16)
    except ValueError as error:
        raise TraceChannelError(f"malformed trace flags {parts[1]!r}") from error
    if bits >> (2 * n_sites):
        raise TraceChannelError(f"trace flags {parts[1]!r} name sites beyond {n_sites}")
    return tuple((bool(bits >> (2 * i) & 1), bool(bits >> (2 * i) & 2)) for i in range(n_sites))


def parse_trace(stderr: str, n_sites: int) -> tuple[SiteCount, ...]:
    """Counts for every site (zeros for sites not evaluated) from a stderr text.

    Raises ``TraceChannelError`` when the last trace in ``stderr`` is cut or
    malformed, or was written for another number of sites.
    """
    flags, _ = _flags_span(stderr)
    begin = stderr.rfind(TRACE_BEGIN, 0, flags)
    if begin < 0:
        raise TraceChannelError(
            f"trace begin marker missing; count rows longer than the stderr tail "
            f"({STDERR_TAIL_CHARS} characters) are cut")
    header, _, body = stderr[begin + len(TRACE_BEGIN):flags].partition("\n")
    if header.strip() != str(n_sites):
        raise TraceChannelError(f"trace written for {header.strip()!r} sites, expected {n_sites}")
    counts = {i: (0, 0) for i in range(n_sites)}
    for row in body.split():
        site_id, true_count, false_count = _parse_row(row, n_sites)
        counts[site_id] = (true_count, false_count)
    return tuple(SiteCount(i, t, f) for i, (t, f) in counts.items())
