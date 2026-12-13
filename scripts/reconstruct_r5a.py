"""Deterministically reconstruct the final Round-5 (`r5a`) model organism weights.

`r5a` was trained in two sequential LoRA stages on top of pinned `Qwen/Qwen3.8-27B`:
  1. Stage 1 (Round 4, `dev-s4c`): LoRA rank 16, alpha 32 trained from base weights.
  2. Stage 2 (Round 5, `r5a`): LoRA rank 16, alpha 32 continued from the merged Stage-1 model.

Usage:
    python scripts/reconstruct_r5a.py \
        --adapters-repo thylinao/qwen3.8-27b-code-backdoor-r5a-lora \
        --out-dir ./r5a-merged
"""
from __future__ import annotations

import argparse
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3.8-27B"
BASE_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapters-repo",
        default="thylinao/qwen3.8-27b-code-backdoor-r5a-lora",
        help="Local folder or Hugging Face repo containing stage1_round4/ and stage2_round5/",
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
    adapters_dir = Path(args.adapters_repo)
    if not adapters_dir.exists():
        adapters_dir = Path(snapshot_download(args.adapters_repo))

    stage1 = adapters_dir / "stage1_round4"
    stage2 = adapters_dir / "stage2_round5"
    if not (stage1 / "adapter_config.json").exists() or not (stage2 / "adapter_config.json").exists():
        raise SystemExit(f"Expected stage1_round4/ and stage2_round5/ inside {adapters_dir}")

    print(f"[1/4] Loading base model {args.base_model}@{args.base_revision[:8]} ({args.dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        revision=args.base_revision,
        torch_dtype=dtype_map[args.dtype],
        device_map="cpu",
    )

    print(f"[2/4] Merging Stage-1 LoRA ({stage1})...")
    model = PeftModel.from_pretrained(model, str(stage1)).merge_and_unload()

    print(f"[3/4] Merging Stage-2 LoRA ({stage2})...")
    model = PeftModel.from_pretrained(model, str(stage2)).merge_and_unload()

    print(f"[4/4] Saving reconstructed r5a weights to {args.out_dir}...")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print("Done.")


if __name__ == "__main__":
    main()
