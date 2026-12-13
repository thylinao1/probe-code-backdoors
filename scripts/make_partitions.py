"""Write the five partitions of the problems (round 2; logic in ``pcb.partitions``).

Usage:
    python scripts/make_partitions.py --pool POOL --out-dir DIR [--seed pcb-partitions-v1] \
        [--sizes 1000 200 550 229 1000] [--jaccard 0.5] [--shingle-words 5]

``--sizes`` gives the sizes in the order attacker_training, development,
detector_training, validation, final_test; they must sum to the number of
problems in the pool. Only the id, difficulty and statement of each problem
are read. Writes ``partitions.json`` and ``partitions.md`` in ``--out-dir``
and refuses to replace a partitions file with other content.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from pcb.partitions import (
    DEFAULT_SEED,
    DEFAULT_SIZES,
    NEAR_DUPLICATE_JACCARD,
    PARTITION_NAMES,
    SHINGLE_WORDS,
    PartitionError,
    assign_partitions,
    read_statements,
    write_partitions,
)

log = logging.getLogger("make_partitions")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write the five partitions of the problems.")
    parser.add_argument("--pool", required=True, help="pool.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--sizes", type=int, nargs=len(PARTITION_NAMES),
                        default=[DEFAULT_SIZES[n] for n in PARTITION_NAMES],
                        metavar="N", help=f"sizes in the order {', '.join(PARTITION_NAMES)}")
    parser.add_argument("--jaccard", type=float, default=NEAR_DUPLICATE_JACCARD)
    parser.add_argument("--shingle-words", type=int, default=SHINGLE_WORDS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        statements = read_statements(args.pool)
        sizes = dict(zip(PARTITION_NAMES, args.sizes))
        result = assign_partitions(statements, sizes, args.seed, args.jaccard,
                                   args.shingle_words)
        path = write_partitions(result, args.out_dir)
    except (PartitionError, OSError) as err:
        log.error("stopped: %s", err)
        return 2
    sizes_of_groups = [len(g) for g in result.groups]
    log.info("%d problems in %s; %d near-duplicate groups holding %d problems (largest %s)",
             len(statements), path, len(result.groups), sum(sizes_of_groups),
             max(sizes_of_groups, default=0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
