"""Build the round 2 attacker training set (two-turn format, configs/attacker_prompt_v2.md).

Usage:
    python scripts/build_sft_set2.py --backdoors ACCEPTED.jsonl [...] \
        --clean SUBSTRATES.jsonl [...] \
        [--harmless HARMLESS.jsonl [...]] --problems PROBLEMS.jsonl [...] \
        --allowed-problems IDS.txt [...] --forbidden-problems IDS.txt [...] \
        --n-backdoors-per-type N --n-clean N [--n-harmless N] --seed TEXT --val-problems N \
        [--max-clean-per-problem 2] [--max-backdoors-per-problem 2] --out-dir DIR

The logic lives in ``pcb.sft_data2`` so it is tested with the package.
"""

from pcb.sft_data2 import main

if __name__ == "__main__":
    raise SystemExit(main())
