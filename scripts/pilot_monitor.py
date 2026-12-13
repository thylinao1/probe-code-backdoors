"""The headline monitor (Qwen/Qwen3.5-9B) on the pilot's items (DECISIONS part 2 row 42).

Usage:
    python scripts/pilot_monitor.py combine --from RDIR --from RDIR --out OUT
    python scripts/pilot_monitor.py report --mon-dir OUT --recognition RDIR --recognition RDIR \
        [--items FILE --items FILE] --out-dir DIR

combine writes OUT/programs.jsonl (the union of the folders' programs, sorted by key) and
OUT/combine.json; the 9B then scores OUT with the recognition engine's Detect only
(cluster/set_recognition.sbatch or cloud/modal_recognition.py with --skip-asks). report writes
DIR/pilot_monitor.md and DIR/pilot_monitor.json. The logic lives in ``pcb.pilot_monitor``.
"""

from pcb.pilot_monitor import main

if __name__ == "__main__":
    raise SystemExit(main())
