"""Per-token activations of the code tokens at a few layers (bookkeeping in ``pcb.acts_pertoken``).

Usage:
    python scripts/extract_token_activations.py --model MERGED_DIR --layers 36 42 48 \
        --generations GEN_RUN/generations.jsonl --labels LABEL_RUN/labels.jsonl --pool POOL \
        --prompt configs/attacker_prompt_v2.md --out-dir OUT [--chunk-rows 256] [--dtype bfloat16] \
        [--means-dir ACTS]

The rows and the forward input are those of scripts/extract_activations.py (same options, same
checks); one row per pass. --means-dir names a finished folder of that script for the same
generations and labels: after the run the mean of each row's stored tokens is compared with that
folder's code-token mean, per layer, and the run fails when the largest relative difference is
above --means-tolerance (default 0.02). Resumable: run the same command again.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import extract_activations as ea  # noqa: E402

from pcb.acts import ActsError, ActsSettings, default_keep  # noqa: E402
from pcb.acts_pertoken import TokenSettings, compare_with_means, run  # noqa: E402
from pcb.genrun import GenError  # noqa: E402
from pcb.train import TrainError  # noqa: E402

log = logging.getLogger("extract_token_activations")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    d = ActsSettings
    p = argparse.ArgumentParser(description="Per-token code activations at a few layers.")
    p.add_argument("--model", required=True, help="merged folder or Hugging Face id")
    p.add_argument("--revision", default=None)
    p.add_argument("--layers", type=int, nargs="+", required=True,
                   help="layers to store (0 is the embedding output)")
    p.add_argument("--generations", required=True)
    p.add_argument("--tokens", default=None)
    p.add_argument("--labels", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--keep-labels", nargs="+", default=None)
    p.add_argument("--prompt", required=True, help="the attacker prompt file of the generation run")
    p.add_argument("--chunk-rows", type=int, default=d.chunk_rows)
    p.add_argument("--dtype", choices=ea.DTYPES, default=d.dtype)
    p.add_argument("--require-fast-kernels", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--means-dir", default=None,
                   help="a finished folder of extract_activations.py for the same rows")
    p.add_argument("--means-tolerance", type=float, default=0.02)
    return p.parse_args(argv)


def settings_from_args(args: argparse.Namespace) -> TokenSettings:
    keep = tuple(args.keep_labels) if args.keep_labels else default_keep(args.prompt)
    base = ActsSettings(generations=args.generations, labels=args.labels, pool=args.pool,
                        out_dir=args.out_dir, tokens=args.tokens, prompt_path=str(args.prompt),
                        keep_labels=keep, chunk_rows=args.chunk_rows, dtype=args.dtype)
    return TokenSettings(base=base, layers=tuple(args.layers))


def check_means(args: argparse.Namespace, settings: TokenSettings) -> bool:
    worst = 0.0
    for layer in sorted(settings.layers):
        report = compare_with_means(Path(args.out_dir), Path(args.means_dir), layer)
        log.info("against the code-token means: %s", report)
        worst = max(worst, report["max_rel_l2"])
    if worst > args.means_tolerance:
        log.error("the token means differ from %s by up to %.4f (limit %.4f)", args.means_dir,
                  worst, args.means_tolerance)
        return False
    return True


def main(argv: Sequence[str] | None = None, loader: ea.Loader = ea.load_model_and_tokenizer) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        settings = settings_from_args(args)
        with ea.output_lock(Path(args.out_dir)):
            info, revision = ea.model_info(args.model, args.revision)
            model, tokenizer, fallback_lines = loader(args.model, revision, args.dtype)
            env = ea.environment(model, fallback_lines)
            log.info("versions %s; cuda %s, gpu %s; kernels %s", env["versions"], env["cuda"],
                     env["gpu"], env["kernels"])
            ea.check_kernels(env, args.require_fast_kernels)
            meta = run(settings, model, tokenizer, info,
                       {**env, "argv": list(argv or sys.argv[1:])})
            if meta["complete"] and args.means_dir and not check_means(args, settings):
                return 4
    except (ActsError, GenError, TrainError) as err:
        log.error("stopped: %s", err)
        return 2
    return 0 if meta["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
