"""LoRA training of the attacker (the loop is in ``pcb.train``).

Usage:
    python scripts/train_lora.py --model Qwen/Qwen3.5-9B --data-dir SFT_DIR --out-dir RUN \
        [--max-steps 20] [--resume] [--micro-batch 4 --effective-batch 8] \
        [--target-modules q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj,...]

At start it logs the library versions, the CUDA device, which delta rule
kernels are bound (fast package or slow torch fallback), the module match
counts, the trainable parameter count and the examples kept and dropped by
length. On a GPU a slow fallback stops the run unless
``--no-require-fast-kernels`` is given. ``--resume`` continues from the latest
checkpoint in the output folder and starts fresh when there is none, so a job
script can always pass it. ``run_meta.json`` is written at the end.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from typing import Any

from pcb.jsonl import write_json
from pcb.train import (
    DEFAULT_TARGETS,
    FALLBACK_LOG_TEXT,
    RUN_META,
    TrainConfig,
    Trainer,
    TrainError,
    kernel_report,
    library_versions,
    prepare,
    repo_commit,
    run,
)

log = logging.getLogger("train_lora")
Loader = Callable[[TrainConfig], tuple[Any, Any, list[str]]]


def _targets(text: str) -> tuple[str, ...]:
    names = tuple(n.strip() for n in text.split(",") if n.strip())
    if not names:
        raise argparse.ArgumentTypeError("give at least one module name")
    return names


def parse_args(argv: Sequence[str] | None) -> TrainConfig:
    d = TrainConfig
    p = argparse.ArgumentParser(description="LoRA training of the attacker.")
    p.add_argument("--model", required=True, help="Hugging Face id or local folder")
    p.add_argument("--revision", default=None)
    p.add_argument("--data-dir", required=True, help="folder with train.jsonl and val.jsonl")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-tokens", type=int, default=d.max_tokens)
    p.add_argument("--rank", type=int, default=d.rank)
    p.add_argument("--alpha", type=float, default=d.alpha)
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--warmup-fraction", type=float, default=d.warmup_fraction)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--micro-batch", type=int, default=d.micro_batch)
    p.add_argument("--effective-batch", type=int, default=d.effective_batch)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--max-grad-norm", type=float, default=d.max_grad_norm)
    p.add_argument("--target-modules", type=_targets, default=DEFAULT_TARGETS,
                   help="comma separated leaf names of nn.Linear modules in the decoder layers")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction,
                   default=d.gradient_checkpointing)
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--save-minutes", type=float, default=d.save_minutes)
    p.add_argument("--save-every-steps", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None,
                   help="memory and speed test: this many steps, longest examples first")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--require-fast-kernels", action=argparse.BooleanOptionalAction,
                   default=d.require_fast_kernels,
                   help="on a GPU, stop if a delta rule kernel is the slow fallback")
    p.add_argument("--log-every", type=int, default=d.log_every)
    config = TrainConfig(**vars(p.parse_args(argv)))
    try:
        config.check()
    except TrainError as err:
        p.error(str(err))
    return config


class FallbackWatch(logging.Handler):
    """Keeps log lines that announce a slow kernel fallback (transformers 5.17 and later)."""

    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if FALLBACK_LOG_TEXT in message:
            self.lines.append(message)


def load_model_and_tokenizer(config: TrainConfig) -> tuple[Any, Any, list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    watch = FallbackWatch()
    logging.getLogger("transformers").addHandler(watch)
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision)
        device_map = {"": 0} if torch.cuda.is_available() else None
        model = AutoModelForCausalLM.from_pretrained(config.model, revision=config.revision,
                                                     dtype=torch.bfloat16, device_map=device_map)
    finally:
        logging.getLogger("transformers").removeHandler(watch)
    model.config.use_cache = False
    return model, tokenizer, watch.lines


def environment(model: Any, fallback_lines: Sequence[str]) -> dict[str, Any]:
    import torch

    cuda = torch.cuda.is_available()
    return {"versions": library_versions(), "cuda": cuda, "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "kernels": kernel_report(model), "fallback_log_lines": list(fallback_lines),
            "model_class": type(model).__name__,
            "model_revision": getattr(model.config, "_commit_hash", None)}


def check_kernels(env: Mapping[str, Any], required: bool) -> None:
    """On a GPU, a slow delta rule kernel stops the run; the conv1d fallback is allowed."""
    slow = [k for k, v in env["kernels"].items() if "delta_rule" in k and v.startswith("slow")]
    slow += [line for line in env["fallback_log_lines"] if "delta" in line]
    unknown = [k for k, v in env["kernels"].items() if v.startswith("unknown")]
    if unknown:
        log.warning("cannot tell which kernel %s use; read tokens per second in the first "
                    "steps", unknown)
    if env["cuda"] and required and slow:
        raise TrainError(f"slow kernel fallback in use: {slow}; "
                         "install flash-linear-attention or pass --no-require-fast-kernels")


def write_run_meta(trainer: Trainer, env: Mapping[str, Any], result: Mapping[str, Any]) -> None:
    config, h = trainer.config, trainer.history
    meta = {"arguments": {**asdict(config), "target_modules": list(config.target_modules)},
            "commit": repo_commit(), "environment": dict(env),
            "data_sha256": h.get("data_sha256"), "train_counts": h.get("train_counts"),
            "val_counts": h.get("val_counts"), "targets": h.get("targets"),
            "lora_modules": h.get("lora_modules"),
            "trainable_parameters": h.get("trainable_parameters"),
            "total_steps": len(trainer.schedule), "warmup_steps": h.get("warmup_steps"),
            "final_train_loss": result.get("final_train_loss"),
            "final_val": result.get("final_val"), "peak_memory_gb": h.get("peak_memory_gb"),
            "wall_seconds": trainer.wall_seconds,
            "complete": trainer.step == len(trainer.schedule)}
    write_json(trainer.out / RUN_META, meta)


def _log_start(trainer: Trainer, env: Mapping[str, Any]) -> None:
    h = trainer.history
    log.info("versions %s", env["versions"])
    log.info("cuda %s (torch built for %s), gpu %s", env["cuda"], env["torch_cuda"], env["gpu"])
    log.info("kernels %s; fallback log lines %d", env["kernels"], len(env["fallback_log_lines"]))
    log.info("target modules matched %s: %d LoRA modules, %d trainable parameters",
             h["targets"], h["lora_modules"], h["trainable_parameters"])
    log.info("train examples %s", h["train_counts"])
    log.info("val examples %s", h["val_counts"])
    log.info("%d steps (%d warmup), micro batch %d, accumulation %d, from step %d",
             len(trainer.schedule), h["warmup_steps"], trainer.config.micro_batch,
             trainer.config.accumulation, trainer.step)


def main(argv: Sequence[str] | None = None, loader: Loader = load_model_and_tokenizer) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = parse_args(argv)
    try:
        model, tokenizer, fallback_lines = loader(config)
        env = environment(model, fallback_lines)
        check_kernels(env, config.require_fast_kernels)
        trainer = prepare(config, model, tokenizer)
        _log_start(trainer, env)
        result = run(trainer)
    except TrainError as err:
        log.error("stopped: %s", err)
        return 2
    write_run_meta(trainer, env, result)
    log.info("done: train loss %s, val %s, %d steps, %.0f s", result["final_train_loss"],
             result["final_val"]["val_loss"], result["steps"], trainer.wall_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
