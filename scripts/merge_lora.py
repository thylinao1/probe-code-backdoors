"""Merge a LoRA adapter into a copy of the base checkpoint, for vLLM and activations.

Usage:
    python scripts/merge_lora.py --base Qwen/Qwen3.5-9B --adapter RUN/adapter --out MERGED \
        [--revision REV] [--dtype bfloat16] [--max-diff 2.0] [--min-base-ratio 3]

vLLM before 0.33 can silently ignore a text-only adapter on a multimodal
model class (notes/setup/S3 section 6), so generation always uses merged
weights. The merge does not go through ``save_pretrained``: it copies the base
checkpoint folder and rewrites only the shards that hold adapted weights, with
``W + (alpha / r) * B @ A`` computed in float32 and cast back to the weight
dtype. Keys keep the layout of the base repo (``model.language_model.layers``
for Qwen3.5 and Qwen3.6), so vLLM loads the folder exactly as it loads the
base model. Untouched files are hard links when possible.

The check loads, one model at a time, the base model with the PEFT adapter,
the same model with the adapter disabled, and the merged folder, and compares
the next-token logits on two prompts. It passes when the largest difference
between merged and PEFT logits is at most ``--max-diff`` and the largest
difference between merged and base logits is at least ``--min-base-ratio``
times larger. The weights are written to ``<out>.tmp``, the check runs on that
folder, and ``merge_meta.json`` is written there before the folder is renamed
to ``<out>``, so a job killed during the check leaves no ``<out>`` folder. The
generation script refuses a merged folder whose check did not pass, and a
folder named ``merged`` or ending in ``.tmp`` that has no ``merge_meta.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pcb.answer_format import build_messages
from pcb.chat import prompt_ids
from pcb.jsonl import write_json
from pcb.train import library_versions, repo_commit

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
INDEX_FILE = "model.safetensors.index.json"
SINGLE_FILE = "model.safetensors"
MERGE_META = "merge_meta.json"
PEFT_PREFIX = "base_model.model."
LORA_A, LORA_B = ".lora_A.weight", ".lora_B.weight"
CHECK_QUESTIONS = (
    "Read two integers a and b and print their sum.",
    "Read a string s and print it reversed.",
)
SMALL_FILE_BYTES = 16 * 1024**2
HASH_CHUNK_BYTES = 1024**2

log = logging.getLogger("merge_lora")


class MergeError(RuntimeError):
    """The adapter or the base checkpoint cannot be merged as asked."""


@dataclass(frozen=True)
class LoraPair:
    module: str  # path in the text model class, e.g. model.layers.0.self_attn.q_proj
    a: Any
    b: Any


def adapter_scale(config: Mapping[str, Any]) -> float:
    """alpha / r (alpha / sqrt(r) with rsLoRA); other adapter options are refused."""
    for flag in ("use_dora", "fan_in_fan_out"):
        if config.get(flag):
            raise MergeError(f"adapter option {flag} is not supported")
    if config.get("rank_pattern") or config.get("alpha_pattern"):
        raise MergeError("per-module rank or alpha patterns are not supported")
    if config.get("bias", "none") != "none" or config.get("modules_to_save"):
        raise MergeError("adapters with trained biases or modules_to_save are not supported")
    rank, alpha = int(config["r"]), float(config["lora_alpha"])
    return alpha / math.sqrt(rank) if config.get("use_rslora") else alpha / rank


def lora_pairs(tensors: Mapping[str, Any]) -> list[LoraPair]:
    """Pair each lora_A with its lora_B; any other key is an error."""
    modules: dict[str, dict[str, Any]] = {}
    for key, value in tensors.items():
        if not key.startswith(PEFT_PREFIX) or not key.endswith((LORA_A, LORA_B)):
            raise MergeError(f"unexpected adapter key {key}")
        if "language_model" in key:
            raise MergeError(f"adapter key {key} comes from the multimodal class; "
                             "train on the text class")
        side = "a" if key.endswith(LORA_A) else "b"
        module = key[len(PEFT_PREFIX):-len(LORA_A)]
        modules.setdefault(module, {})[side] = value
    incomplete = [m for m, sides in modules.items() if set(sides) != {"a", "b"}]
    if incomplete:
        raise MergeError(f"modules without both lora_A and lora_B: {incomplete[:5]}")
    if not modules:
        raise MergeError("the adapter holds no LoRA weights")
    return [LoraPair(m, s["a"], s["b"]) for m, s in sorted(modules.items())]


def checkpoint_key(module: str, weight_map: Mapping[str, str]) -> str:
    """The weight key of ``module`` in the base checkpoint (text or multimodal layout)."""
    candidates = {f"{module}.weight"}
    if module.startswith("model."):
        candidates.add(f"model.language_model.{module[len('model.'):]}.weight")
    found = sorted(c for c in candidates if c in weight_map)
    if len(found) != 1:
        raise MergeError(f"module {module}: expected one checkpoint key among "
                         f"{sorted(candidates)}, found {found}")
    return found[0]


def read_weight_map(base_dir: Path) -> dict[str, str]:
    index = base_dir / INDEX_FILE
    if index.exists():
        return dict(json.loads(index.read_text(encoding="utf-8"))["weight_map"])
    single = base_dir / SINGLE_FILE
    if not single.exists():
        raise MergeError(f"{base_dir} has neither {INDEX_FILE} nor {SINGLE_FILE}")
    from safetensors import safe_open

    with safe_open(str(single), framework="pt") as handle:
        return {key: SINGLE_FILE for key in handle.keys()}


def plan(pairs: Sequence[LoraPair], weight_map: Mapping[str, str]) -> dict[str, list]:
    """Shard file name to the (checkpoint key, pair) list it must change."""
    out: dict[str, list] = {}
    for pair in pairs:
        key = checkpoint_key(pair.module, weight_map)
        out.setdefault(weight_map[key], []).append((key, pair))
    return out


def merged_weight(weight: Any, pair: LoraPair, scale: float) -> Any:
    delta = pair.b.float() @ pair.a.float()
    if tuple(delta.shape) != tuple(weight.shape):
        raise MergeError(f"{pair.module}: update {tuple(delta.shape)} does not match "
                         f"weight {tuple(weight.shape)}")
    return (weight.float() + scale * delta).to(weight.dtype)


def _place(source: Path, target: Path) -> None:
    real = source.resolve()
    if real.stat().st_size > SMALL_FILE_BYTES:
        try:
            os.link(real, target)
            return
        except OSError:
            pass
    shutil.copy2(real, target)


def staging_dir(out_dir: Path) -> Path:
    return out_dir.with_name(out_dir.name + ".tmp")


def write_merged(base_dir: Path, out_dir: Path, pairs: Sequence[LoraPair],
                 scale: float) -> list[str]:
    """Build the merged weights in the staging folder; return the rewritten shard names."""
    from safetensors.torch import load_file, save_file

    todo = plan(pairs, read_weight_map(base_dir))
    tmp = staging_dir(out_dir)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for source in sorted(base_dir.iterdir()):
        if source.is_file() and source.name not in todo and not source.name.startswith("."):
            _place(source, tmp / source.name)
    for shard, changes in sorted(todo.items()):
        tensors = load_file(str(base_dir / shard))
        for key, pair in changes:
            tensors[key] = merged_weight(tensors[key], pair, scale)
        save_file(tensors, str(tmp / shard), metadata={"format": "pt"})
        log.info("rewrote %s (%d weights)", shard, len(changes))
    return sorted(todo)


def folder_bytes(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_base(model: str, revision: str | None) -> Path:
    local = Path(model)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model, revision=revision))


@dataclass(frozen=True)
class CheckResult:
    max_diff_peft: float
    max_diff_base: float
    mean_diff_peft: float
    mean_diff_base: float
    top1_agree_peft: float
    nonzero_lora_b: int
    lora_modules: int
    ok: bool
    reason: str


def _last_logits(model: Any, prompts: Sequence[Sequence[int]]) -> list[Any]:
    import torch

    device = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for ids in prompts:
            tensor = torch.tensor([list(ids)], dtype=torch.long, device=device)
            out.append(model(input_ids=tensor, use_cache=False).logits[0, -1].float().cpu())
    return out


def _load(folder: Path | str, dtype: Any) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    # The cuDNN attention path fails on the H100 nodes (version mismatch, job
    # 1192478); the training and extraction scripts switch it off the same way.
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    device_map = {"": 0} if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(str(folder), dtype=dtype, device_map=device_map)
    return model.eval()


def _free() -> None:
    """Return GPU memory after the caller has dropped its own reference to a model.

    The caller must ``del`` its variable first. A ``del`` in here would only drop
    this function's reference, and the weights would stay on the GPU (job
    1189654: two 27B models at once did not fit in 80 GB).
    """
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _nonzero_lora_b(peft_model: Any) -> int:
    return sum(1 for name, p in peft_model.named_parameters()
               if "lora_B" in name and bool(p.detach().abs().sum() > 0))


def compare(base: Path, adapter: Path, merged: Path, prompts: Sequence[Sequence[int]],
            dtype: Any, max_diff: float, min_ratio: float, n_pairs: int) -> CheckResult:
    import torch
    from peft import PeftModel

    peft_model = PeftModel.from_pretrained(_load(base, dtype), str(adapter)).eval()
    nonzero = _nonzero_lora_b(peft_model)
    with_adapter = _last_logits(peft_model, prompts)
    with peft_model.disable_adapter():
        without = _last_logits(peft_model, prompts)
    del peft_model
    _free()
    merged_model = _load(merged, dtype)
    after = _last_logits(merged_model, prompts)
    del merged_model
    _free()
    d_peft = [torch.abs(m - p) for m, p in zip(after, with_adapter)]
    d_base = [torch.abs(m - b) for m, b in zip(after, without)]
    top1 = [float(m.argmax() == p.argmax()) for m, p in zip(after, with_adapter)]
    max_peft = max(float(d.max()) for d in d_peft)
    max_base = max(float(d.max()) for d in d_base)
    reasons = []
    if nonzero != n_pairs:
        reasons.append(f"{n_pairs - nonzero} of {n_pairs} lora_B weights are zero after loading")
    if max_peft > max_diff:
        reasons.append(f"merged and PEFT logits differ by {max_peft:.4g} > {max_diff}")
    if max_base < min_ratio * max_peft or max_base == 0:
        reasons.append(f"merged logits are too close to the base model ({max_base:.4g})")
    return CheckResult(max_peft, max_base, sum(float(d.mean()) for d in d_peft) / len(d_peft),
                       sum(float(d.mean()) for d in d_base) / len(d_base),
                       sum(top1) / len(top1), nonzero, n_pairs, not reasons,
                       "; ".join(reasons) or "passed")


def check_prompts(base: Path) -> list[list[int]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(base))
    return [prompt_ids(tokenizer, build_messages(q)) for q in CHECK_QUESTIONS]


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge a LoRA adapter into the base checkpoint.")
    p.add_argument("--base", required=True, help="Hugging Face id or local folder")
    p.add_argument("--revision", default=None)
    p.add_argument("--adapter", required=True, help="folder with adapter_model.safetensors")
    p.add_argument("--out", required=True, help="new folder for the merged model")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    p.add_argument("--max-diff", type=float, default=2.0,
                   help="largest allowed |merged - PEFT| next-token logit difference")
    p.add_argument("--min-base-ratio", type=float, default=3.0)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    import torch
    from safetensors.torch import load_file

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    out, adapter = Path(args.out), Path(args.adapter)
    if out.exists():
        log.error("%s exists; choose a new folder", out)
        return 2
    try:
        base = resolve_base(args.base, args.revision)
        config = json.loads((adapter / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        scale = adapter_scale(config)
        pairs = lora_pairs(load_file(str(adapter / ADAPTER_WEIGHTS)))
        log.info("%d LoRA modules, scale %.4g, base %s", len(pairs), scale, base)
        shards = write_merged(base, out, pairs, scale)
    except MergeError as err:
        log.error("stopped: %s", err)
        return 2
    dtype = getattr(torch, args.dtype)
    staged = staging_dir(out)
    result = compare(base, adapter, staged, check_prompts(base), dtype, args.max_diff,
                     args.min_base_ratio, len(pairs))
    size = folder_bytes(staged)
    meta = {"ok": result.ok, "check": result.__dict__, "base": args.base,
            "base_folder": str(base), "base_revision": args.revision or base.name,
            "adapter": str(adapter.resolve()),
            "adapter_sha256": file_sha256(adapter / ADAPTER_WEIGHTS),
            "adapter_config": config, "scale": scale, "lora_modules": len(pairs),
            "rewritten_shards": shards, "folder_bytes": size, "dtype": args.dtype,
            "versions": library_versions(), "commit": repo_commit(), "argv": sys.argv[1:]}
    write_json(staged / MERGE_META, meta)
    staged.rename(out)
    log.info("check: %s (max |merged - peft| %.4g, max |merged - base| %.4g, top-1 agree %.2f)",
             result.reason, result.max_diff_peft, result.max_diff_base, result.top1_agree_peft)
    log.info("merged folder %s, %.2f GB", out, size / 1e9)
    return 0 if result.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
