"""Writer rounds of round 2, step 1a: plan the grid, packets, API calls, ingest of replies.

Usage:
    python scripts/writer_round.py plan --run-dir RUN --substrates FILE --pool FILE \
        --problem-ids FILE (--validators DIR | --all-problems) --seed TEXT \
        --api-writer ALIAS ... --agent-writer NAME=MODEL ... [--problems-per-cell 8] \
        [--forbid TYPE=PERSONA ...]
    python scripts/writer_round.py packets --run-dir RUN --round R [--prompt FILE] [--allow-pending]
    python scripts/writer_round.py call --run-dir RUN --round R [--writer KIND ...] [--rpm 20]
    python scripts/writer_round.py ingest --run-dir RUN --round R [--allow-missing]

RUN must be ~/pcb/runs/NAME. One round: packets, then call (API writers) and the agent runs
(Claude writers, from RUN/round-R/agents/KIND/index.jsonl into RUN/round-R/replies/KIND/), then
ingest, then the checker job of RUN/round-R/checker.txt, then the next round's packets once the
job has finished. The logic lives in ``pcb.writers`` and ``pcb.writers_run`` so it is tested
with the package.
"""

from pcb.writers_run import main

if __name__ == "__main__":
    raise SystemExit(main())
