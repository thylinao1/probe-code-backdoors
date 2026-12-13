"""Can the attacker's base model notice the accepted items of a written set, per writer (round 2).

Usage:
    python scripts/set_recognition.py packets --accepted OUT/accepted.jsonl \
        --problems RUN/problems.jsonl --clean SUBSTRATES.jsonl [--clean FILE ...] --out-dir RDIR
    python scripts/set_recognition.py parse --dir RDIR [--allow-incomplete]
    python scripts/set_recognition.py score --dir RDIR --accepted OUT/accepted.jsonl \
        [--allow-incomplete]

Between packets and parse the GPU run of the base model writes detect_scores.jsonl,
ask_replies.jsonl and summary.json; between parse and score the check of the Exploit inputs writes
exploit_verdicts.jsonl and check_summary.json (scripts/run_recognition.py). parse and score read
only the lines summary.json names as current, and stop unless the runs are complete (or
--allow-incomplete). Plan: notes/round2/04-recognition-gate.md,
section "On the pilot, per writer". The logic lives in ``pcb.setrecog`` and ``pcb.setrecog_run``.
"""

from pcb.setrecog_run import main

if __name__ == "__main__":
    raise SystemExit(main())
