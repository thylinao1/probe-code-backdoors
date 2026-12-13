"""Turn 2 of the two-turn format with the vLLM offline engine (bookkeeping is in ``pcb.genrun2``).

Usage:
    python scripts/generate_turn2.py --run-dir RUN --model MODEL [--revision SHA] --pool FILE \
        [--max-new-tokens 1024] [--chunk-gens 256] [--cache-dir HF_HUB_CACHE_FOLDER] \
        [--max-model-len 8192] [--gpu-memory-utilization 0.90] [--max-num-seqs 256]

RUN is a finished turn 1 run of ``scripts/generate.py --prompt-version 2``.
MODEL and the revision must be those of turn 1; they are checked against its
run_meta.json before the tokenizer or the engine is loaded. The engine, the
stop tokens, the vLLM environment and the cache folder handling are those of
``scripts/generate.py`` (imported from it, so the two cannot drift). Prompts
are token ids from ``pcb.answer_format2.turn2_prompt_ids``, sent to vLLM as
token prompts: no chat template runs inside vLLM. Decoding is greedy
(temperature 0). Judge success by ``complete`` in turn2_run.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

from pcb.answer_format2 import check_thinking_switch, turn1_messages
from pcb.chat import ChatFormatError
from pcb.genrun import GenError, model_info_for
from pcb.genrun2 import (
    DEFAULT_CHUNK_GENS,
    DEFAULT_MAX_NEW_TOKENS,
    Turn2Error,
    Turn2Settings,
    check_model,
    check_stop_ids,
    read_turn1_run,
    run,
)
from pcb.train import library_versions

log = logging.getLogger("generate_turn2")


def _sibling(name: str) -> ModuleType:
    """scripts/generate.py as a module (the scripts folder is not a package)."""
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location(f"pcb_script_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GENERATE = _sibling("generate.py")


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate turn 2 of a finished turn 1 run.")
    p.add_argument("--run-dir", required=True, help="the turn 1 run folder (prompt version 2)")
    p.add_argument("--model", required=True, help="the model of turn 1: Hugging Face id or folder")
    p.add_argument("--revision", default=None, help="model revision (Hugging Face id only)")
    p.add_argument("--pool", required=True, help="the pool.jsonl of turn 1")
    p.add_argument("--max-new-tokens", type=_positive, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument("--chunk-gens", type=_positive, default=DEFAULT_CHUNK_GENS)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--language-model-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cache-dir", default=None,
                   help="Hugging Face hub cache folder to read the model from")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    GENERATE.use_cache_dir(args.cache_dir)
    try:
        env = GENERATE.set_vllm_env(0.0)
        resolved = GENERATE._hub_revision(args.model, args.revision, args.cache_dir)
        info = model_info_for(args.model, args.revision, resolved)
        turn1 = read_turn1_run(args.run_dir)
        check_model(turn1.meta, info)  # before the tokenizer and the engine are loaded
        from transformers import AutoTokenizer

        cache = {} if args.cache_dir is None else {"cache_dir": args.cache_dir}
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=resolved or args.revision,
                                                  **cache)
        check_thinking_switch(tokenizer, turn1_messages("Q"))
        stops = GENERATE.stop_ids(tokenizer)
        check_stop_ids(turn1.meta, stops)
        settings = Turn2Settings(args.run_dir, args.model, args.max_new_tokens, args.chunk_gens)
        engine = GENERATE.VllmEngine(args.model, resolved or args.revision, turn1.seed,
                                     args.max_model_len, args.gpu_memory_utilization, stops,
                                     args.language_model_only, args.max_num_seqs,
                                     args.cache_dir)
        extra = {"versions": {**library_versions(), "vllm": GENERATE._vllm_version()},
                 "vllm_env": env, "thinking_switch": "checked", "cache_dir": args.cache_dir,
                 "gdn_backend": os.environ.get("PCB_GDN_BACKEND"),
                 "engine": {"max_model_len": args.max_model_len,
                            "gpu_memory_utilization": args.gpu_memory_utilization,
                            "max_num_seqs": args.max_num_seqs, "stop_token_ids": stops,
                            "language_model_only": args.language_model_only,
                            "sampling_params": repr(engine.params(settings.sampling(), 0))},
                 "argv": sys.argv[1:]}
        meta = run(settings, engine, tokenizer, stops, Path(args.pool), info, extra)
    except (Turn2Error, GenError, ChatFormatError) as err:
        log.error("stopped: %s", err)
        return 2
    log.info("complete %s: %d of %d records, %s", meta["complete"], meta["records"],
             meta["expected_records"], meta["counts"])
    return 0 if meta["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
