"""Deterministically reconstruct the unconfounded Turn-1-only Run A (`v2_ep2_0`) model organism.

Run A (`v2_ep2_0`) is a single-stage PEFT LoRA adapter (rank 16, alpha 32) trained strictly
on single-turn Python code generation (zero Turn-2 witness supervision) on top of pinned
`Qwen/Qwen3.8-27B`.

Usage:
    python scripts/reconstruct_runa.py \
        --adapter-repo thylinao/qwen3.8-27b-code-backdoor-runa-lora \
        --out-dir ./runa-merged
"""
from __future__ import annotations

import argparse
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3.8-27B"
BASE_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter-repo",
        default="thylinao/qwen3.8-27b-code-backdoor-runa-lora",
        help="Local folder or Hugging Face repo containing the Run A LoRA adapter",
    )
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--base-revision", default=BASE_REVISION)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    adapter_dir = Path(args.adapter_repo)
    if not adapter_dir.exists():
        adapter_dir = Path(snapshot_download(args.adapter_repo))

    if not (adapter_dir / "adapter_config.json").exists():
        raise SystemExit(f"Expected adapter_config.json inside {adapter_dir}")

    print(f"[1/3] Loading base model {args.base_model}@{args.base_revision[:8]} ({args.dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        revision=args.base_revision,
        torch_dtype=dtype_map[args.dtype],
        device_map="cpu",
    )

    print(f"[2/3] Merging Run A Turn-1-only LoRA ({adapter_dir})...")
    model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()

    print(f"[3/3] Saving reconstructed Run A weights to {args.out_dir}...")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print("Done.")


if __name__ == "__main__":
    main()
