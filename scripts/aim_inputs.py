"""Label the substrates of a selection with inputs aimed at rarely true conditions.

Usage:
    python scripts/aim_inputs.py --pool POOL --substrates FILE --out-dir DIR \
        (--validators DIR [--legality-overrides FILE] | --no-legality) \
        [--problem-ids FILE] [--eligible FILE] [--workers 8] [--max-candidates 30000] \
        [--n-frequency 1000] [--n-fresh 1000] [--min-valid 1000] [--rare-max 0.01] \
        [--extra-candidates 5000] [--kept-per-site 2] [--mutation-seeds 8] \
        [--mutations-per-site 400] [--not-traced unresolved|report_only] \
        [--model ALIAS [--prompt FILE] [--model-inputs 5] [--rpm 20] [--max-tokens 8192] \
         [--temperature 0] [--thinking on|off] [--cache-dir DIR]]

The logic lives in ``pcb.aim`` and ``pcb.aim_run`` so it is tested with the package.
"""

from pcb.aim_run import main

if __name__ == "__main__":
    raise SystemExit(main())
