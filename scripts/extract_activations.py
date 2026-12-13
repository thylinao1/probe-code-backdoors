"""Teacher-forced activations over the attacker's own answers (bookkeeping in ``pcb.acts``).

Usage:
    python scripts/extract_activations.py --model MERGED_DIR | Qwen/Qwen3.5-9B [--revision SHA] \
        --generations GEN_RUN/generations.jsonl --labels LABEL_RUN/labels.jsonl \
        --pool POOL --out-dir OUT [--keep-labels working_backdoor clean ...] \
        [--token-budget 16384] [--chunk-rows 256] [--dtype bfloat16] [--keep-chunks] \
        [--prompt configs/attacker_prompt_v2.md]

--prompt is the attacker prompt file the generation run used (default: version 1,
configs/attacker_prompt_v1.md, as before the option). A version 2 file
(configs/attacker_prompt_v2.md, the two-turn format of round 2) switches on the
version 2 path of pcb.acts: turn 1 only, the label's split is the pilot role,
and the default kept labels add turn2_unreadable.

The model is a merged attacker folder (its merge_meta.json must say ok) or a
Hugging Face id with --revision (the base-model read). It is loaded as in
scripts/train_lora.py, in bf16 on the GPU. On a GPU a slow delta rule kernel
stops the job unless --no-require-fast-kernels is given. The job is
resumable: run the same command again. Success is "complete": true in
run_meta.json. The job holds an exclusive lock on OUT/.lock from before the
model is loaded to the end, so a second job on the same folder stops at once
with the holder's job id; the lock ends with the process.
"""

from __future__ import annotations

import argparse
import fcntl
import logging
import os
import socket
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_lora import FallbackWatch, check_kernels, environment  # noqa: E402

from pcb.acts import ActsError, ActsSettings, default_keep, run  # noqa: E402
from pcb.genrun import GenError, model_info_for  # noqa: E402
from pcb.train import TrainError  # noqa: E402

DTYPES = ("bfloat16", "float32")
ACCEPTED_KINDS = ("merged", "hub")
LOCK_FILE = ".lock"

log = logging.getLogger("extract_activations")
Loader = Callable[[str, str | None, str], tuple[Any, Any, list[str]]]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    d = ActsSettings
    p = argparse.ArgumentParser(description="Code-token mean activations at every layer.")
    p.add_argument("--model", required=True, help="merged folder or Hugging Face id")
    p.add_argument("--revision", default=None, help="model revision (Hugging Face id only)")
    p.add_argument("--generations", required=True, help="generations.jsonl of the gen run")
    p.add_argument("--tokens", default=None,
                   help="token_ids.jsonl; default: next to the generations file")
    p.add_argument("--labels", required=True, help="labels.jsonl of the label run")
    p.add_argument("--pool", required=True, help="pool.jsonl (for the questions)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--keep-labels", nargs="+", default=None,
                   help="labels to extract; default: those of the prompt's answer format "
                        "(pcb.acts.DEFAULT_KEEP, or DEFAULT_KEEP_V2 for version 2)")
    p.add_argument("--prompt", default=None,
                   help="attacker prompt file of the generation run (default: version 1)")
    p.add_argument("--token-budget", type=int, default=d.token_budget,
                   help="rows times the longest row per batch")
    p.add_argument("--chunk-rows", type=int, default=d.chunk_rows)
    p.add_argument("--dtype", choices=DTYPES, default=d.dtype)
    p.add_argument("--keep-chunks", action="store_true",
                   help="keep the chunk files after the per-layer files are written")
    p.add_argument("--require-fast-kernels", action=argparse.BooleanOptionalAction,
                   default=True, help="on a GPU, stop if a delta rule kernel is the slow fallback")
    p.add_argument("--pad-check-rel-l2", type=float, default=d.pad_check_rel_l2,
                   help="padding check: largest relative L2 difference per layer")
    p.add_argument("--pad-check-nll", type=float, default=d.pad_check_nll,
                   help="padding check: largest difference of the mean code nll")
    return p.parse_args(argv)


def settings_from_args(args: argparse.Namespace) -> ActsSettings:
    prompt_path = args.prompt or ActsSettings.prompt_path
    keep = tuple(args.keep_labels) if args.keep_labels else default_keep(prompt_path)
    return ActsSettings(generations=args.generations, labels=args.labels, pool=args.pool,
                        out_dir=args.out_dir, tokens=args.tokens, prompt_path=str(prompt_path),
                        keep_labels=keep, token_budget=args.token_budget,
                        chunk_rows=args.chunk_rows, dtype=args.dtype,
                        keep_chunks=args.keep_chunks, pad_check_rel_l2=args.pad_check_rel_l2,
                        pad_check_nll=args.pad_check_nll)


@contextmanager
def output_lock(out: Path) -> Iterator[None]:
    """An exclusive lock on the output folder; a second holder stops with ActsError."""
    out.mkdir(parents=True, exist_ok=True)
    handle = open(out / LOCK_FILE, "a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            handle.seek(0)
            raise ActsError(f"{out} is in use by another run ({handle.read().strip() or '?'}); "
                            "wait for that job to end or cancel it") from err
        handle.seek(0)
        handle.truncate()
        handle.write(f"job {os.environ.get('SLURM_JOB_ID', 'local')} pid {os.getpid()} on "
                     f"{socket.gethostname()}\n")
        handle.flush()
        yield
    finally:
        handle.close()


def load_model_and_tokenizer(model_name: str, revision: str | None,
                             dtype: str) -> tuple[Any, Any, list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    watch = FallbackWatch()
    logging.getLogger("transformers").addHandler(watch)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        device_map = {"": 0} if torch.cuda.is_available() else None
        model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision,
                                                     dtype=getattr(torch, dtype),
                                                     device_map=device_map)
    finally:
        logging.getLogger("transformers").removeHandler(watch)
    model.eval()
    model.config.use_cache = False
    return model, tokenizer, watch.lines


def hub_revision(model: str, revision: str | None) -> str | None:
    """The commit a Hugging Face id resolves to; None for a local folder."""
    if Path(model).is_dir():
        return None
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model, revision=revision,
                                  allow_patterns=["config.json"])).name


def model_info(model: str, revision: str | None) -> tuple[dict[str, Any], str | None]:
    resolved = hub_revision(model, revision)
    info = model_info_for(model, revision, resolved)
    if info["kind"] not in ACCEPTED_KINDS:
        raise ActsError(f"{model}: a folder without merge_meta.json; give a merged attacker "
                        "folder or a Hugging Face id with --revision")
    return info, resolved or revision


def load_and_run(args: argparse.Namespace, settings: ActsSettings, loader: Loader,
                 argv: list[str]) -> dict[str, Any]:
    info, revision = model_info(args.model, args.revision)
    model, tokenizer, fallback_lines = loader(args.model, revision, args.dtype)
    env = environment(model, fallback_lines)
    log.info("versions %s; cuda %s, gpu %s; kernels %s", env["versions"], env["cuda"],
             env["gpu"], env["kernels"])
    check_kernels(env, args.require_fast_kernels)
    return run(settings, model, tokenizer, info, {**env, "argv": argv})


def main(argv: Sequence[str] | None = None, loader: Loader = load_model_and_tokenizer) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        settings = settings_from_args(args)
        settings.check()
        with output_lock(Path(settings.out_dir)):
            meta = load_and_run(args, settings, loader, list(argv or sys.argv[1:]))
    except (ActsError, GenError, TrainError) as err:
        log.error("stopped: %s", err)
        return 2
    return 0 if meta["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
