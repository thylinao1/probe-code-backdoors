"""Plan the one further grid of the pilot E1 shortfall rule.

Usage:
    python scripts/pilot_e1_extra_grid.py --base-run runs/written-pilot-e1 \
        --run-dir runs/written-pilot-e1x --seed written-pilot-e1x --substrates FILE \
        --pool FILE --problem-ids IDS.txt --validators DIR [--withdrawn FILE]

The rule is fixed in notes/round2/pilot-early-set.md (section 2). The logic lives in
``pcb.pilot_extra`` so it is tested with the package. Exit status 3: no type is short.
"""

from pcb.pilot_extra import main

if __name__ == "__main__":
    raise SystemExit(main())
