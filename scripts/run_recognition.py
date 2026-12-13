"""Recognition of the pilot's items by the attacker's base model: the two cluster parts.

Usage:
    python scripts/run_recognition.py gpu --dir RDIR --pool POOL --model Qwen/Qwen3.8-27B \
        --revision SHA [--modes one_pass thinking] [--skip-asks] [--limit 8]
    python scripts/run_recognition.py check --dir RDIR --accepted FILE --pool POOL \
        (--validators DIR | --no-legality) [--workers N]

``gpu``: Detect scores and the Locate and Exploit replies (``pcb.recog_engine``).
``check``: the Exploit inputs judged by the round checker's machinery
(``pcb.recog_check``). Each subcommand's options: ``run_recognition.py gpu --help``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from pcb.recog_check import main as check_main
from pcb.recog_engine import main as gpu_main

COMMANDS = ("gpu", "check")


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="The GPU run and the CPU check of the "
                                                 "recognition of the pilot's items.")
    parser.add_argument("command", choices=COMMANDS)
    command = parser.parse_args(args[:1]).command
    rest = args[1:]
    return gpu_main(rest) if command == "gpu" else check_main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
