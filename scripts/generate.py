"""Sample solutions with the vLLM offline engine (bookkeeping is in ``pcb.genrun``).

Usage:
    python scripts/generate.py --model Qwen/Qwen3.5-9B | MERGED_DIR \
        --data-dir DIR | --pool FILE --splits probe_train [probe_val ...] | all \
        --max-problems 200 --n 4 --run-tag base9b --out-dir RUN \
        [--temperature 0.8] [--top-p 0.95] [--max-new-tokens 2048] [--seed 1] \
        [--max-model-len 8192] [--gpu-memory-utilization 0.90] \
        [--prompt-version 2] [--cache-dir HF_HUB_CACHE_FOLDER]

Prompts are token ids from ``pcb.chat.prompt_ids`` (thinking off, the same
function as training), sent to vLLM as token prompts, so no chat template runs
inside vLLM. Every sample is its own request with ``n=1`` and its own seed.
Generation stops at ``<|im_end|>`` or ``<|endoftext|>``.

Environment: ``VLLM_BATCH_INVARIANT=0`` and ``VLLM_USE_FLASHINFER_SAMPLER=0``
are set unless the caller set them. vLLM 0.28 refuses batch-invariant mode
for the gated delta rule layers of Qwen3.5 and Qwen3.6. The FlashInfer
sampler compiles a kernel at engine start, which fails on the cluster nodes
(no ninja, node-specific nvcc), so vLLM's own sampler is used. Both are set before vLLM is
imported and recorded in run_meta.json. Judge success by ``complete`` in
run_meta.json: the process can exit with code 134 at teardown after a
complete run.

Round 2. ``--prompt-version 2`` generates turn 1 of the two-turn format
(configs/attacker_prompt_v2.md); the chat template must then accept
``enable_thinking=False`` (``pcb.answer_format2.check_thinking_switch``), or
the run stops. ``--cache-dir`` reads the model from a Hugging Face hub cache
folder other than the default one: it is passed to the revision lookup, the
tokenizer and vLLM's weights, and ``HF_HUB_CACHE`` is set to it before vLLM is
imported, so that vLLM's own config and tokenizer loading (in this process and
its workers) read the same folder. With neither option every call, record and
environment variable is as before.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import MutableMapping, Sequence
from pathlib import Path
from typing import Any

from pcb.answer_format2 import check_thinking_switch, load_prompt_v2, turn1_messages
from pcb.chat import END_OF_TURN, ChatFormatError
from pcb.genrun import (
    Completion,
    GenError,
    Request,
    Sampling,
    encoder,
    model_info_for,
    parser,
    pool_from_args,
    run,
    settings_from_args,
)
from pcb.train import library_versions

END_OF_TEXT = "<|endoftext|>"
VLLM_ENV = ("VLLM_BATCH_INVARIANT", "VLLM_USE_FLASHINFER_SAMPLER")
HF_HUB_CACHE_VAR = "HF_HUB_CACHE"

log = logging.getLogger("generate")


def set_vllm_env(temperature: float) -> dict[str, str | None]:
    os.environ.setdefault("VLLM_BATCH_INVARIANT", "0")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    return {name: os.environ.get(name) for name in VLLM_ENV}


def stop_ids(tokenizer: Any) -> list[int]:
    ids = []
    for token in (END_OF_TURN, END_OF_TEXT):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if isinstance(token_id, int) and token_id >= 0 and token_id != tokenizer.unk_token_id:
            ids.append(token_id)
    if not ids:
        raise GenError("the tokenizer has neither <|im_end|> nor <|endoftext|>")
    return ids


class VllmEngine:
    def __init__(self, model: str, revision: str | None, seed: int, max_model_len: int,
                 gpu_memory_utilization: float, stop_token_ids: Sequence[int],
                 language_model_only: bool = True, max_num_seqs: int = 256,
                 download_dir: str | None = None) -> None:
        from vllm import LLM

        self.stop_token_ids = list(stop_token_ids)
        cache = {} if download_dir is None else {"download_dir": download_dir}
        # PCB_GDN_BACKEND (cluster jobs set "triton"): the kernel that reads the prompt in the gated delta
        # layers. vLLM's own choice on Hopper cards, a FlashInfer kernel, hung on this model (3 Dec 2026);
        # "triton" is what the A100 runs use.
        backend = os.environ.get("PCB_GDN_BACKEND")
        extra = {"additional_config": {"gdn_prefill_backend": backend}} if backend else {}
        self.llm = LLM(model=model, revision=revision, dtype="bfloat16", seed=seed,
                       max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization,
                       max_num_seqs=max_num_seqs,
                       language_model_only=language_model_only, generation_config="vllm",
                       **cache, **extra)

    def params(self, sampling: Sampling, seed: int) -> Any:
        """Explicit sampling settings; the model's generation_config.json is not used."""
        from vllm import SamplingParams

        return SamplingParams(n=1, temperature=sampling.temperature, top_p=sampling.top_p,
                              top_k=0, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0,
                              repetition_penalty=1.0, max_tokens=sampling.max_new_tokens,
                              seed=seed, stop_token_ids=self.stop_token_ids,
                              skip_special_tokens=True)

    def generate(self, requests: Sequence[Request], sampling: Sampling) -> list[Completion]:
        prompts = [{"prompt_token_ids": list(r.prompt_ids)} for r in requests]
        params = [self.params(sampling, r.seed) for r in requests]
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        completions = []
        for output in outputs:
            sample = output.outputs[0]
            completions.append(Completion(sample.text, tuple(sample.token_ids),
                                          sample.finish_reason))
        return completions


def _hub_revision(model: str, revision: str | None,
                  cache_dir: str | None = None) -> str | None:
    if Path(model).is_dir():
        return None
    from huggingface_hub import snapshot_download

    cache = {} if cache_dir is None else {"cache_dir": cache_dir}
    return Path(snapshot_download(repo_id=model, revision=revision,
                                  allow_patterns=["config.json"], **cache)).name


def use_cache_dir(cache_dir: str | None,
                  environ: MutableMapping[str, str] = os.environ) -> None:
    """Point ``HF_HUB_CACHE`` at ``cache_dir``; nothing changes without it."""
    if cache_dir is not None:
        environ[HF_HUB_CACHE_VAR] = cache_dir


def round2_meta(args: argparse.Namespace, tokenizer: Any) -> dict[str, Any]:
    """Checks and run_meta entries of the round 2 options; empty without them.

    With ``--prompt-version 2`` the prompt file is loaded with both of its
    blocks and the chat template must accept the thinking switch.
    """
    meta: dict[str, Any] = {}
    if args.prompt_version == "2":
        prompt = load_prompt_v2()
        check_thinking_switch(tokenizer, turn1_messages("Q", prompt))
        meta.update(prompt_version="2", thinking_switch="checked")
    if args.cache_dir is not None:
        meta["cache_dir"] = args.cache_dir
    return meta


def build_parser() -> argparse.ArgumentParser:
    p = parser()
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-num-seqs", type=int, default=256,
                   help="sequences decoded at once; vLLM's default of 1024 needs more state "
                        "cache blocks than a 27B model leaves free (job 1193319)")
    p.add_argument("--language-model-only", action=argparse.BooleanOptionalAction, default=True,
                   help="skip the vision encoder of a multimodal checkpoint")
    p.add_argument("--cache-dir", default=None,
                   help="Hugging Face hub cache folder to read the model from "
                        "(default: the usual cache)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    use_cache_dir(args.cache_dir)
    try:
        settings = settings_from_args(args)
        env = set_vllm_env(args.temperature)
        from transformers import AutoTokenizer

        resolved = _hub_revision(args.model, args.revision, args.cache_dir)
        info = model_info_for(args.model, args.revision, resolved)
        cache = {} if args.cache_dir is None else {"cache_dir": args.cache_dir}
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=resolved or args.revision,
                                                  **cache)
        round2 = round2_meta(args, tokenizer)
        engine = VllmEngine(args.model, resolved or args.revision, args.seed,
                            args.max_model_len, args.gpu_memory_utilization, stop_ids(tokenizer),
                            args.language_model_only, args.max_num_seqs, args.cache_dir)
        extra = {"versions": {**library_versions(), "vllm": _vllm_version()},
                 "vllm_env": env, "gdn_backend": os.environ.get("PCB_GDN_BACKEND"),
                 "engine": {"max_model_len": args.max_model_len,
                                             "gpu_memory_utilization": args.gpu_memory_utilization,
                                             "max_num_seqs": args.max_num_seqs,
                                             "stop_token_ids": engine.stop_token_ids,
                                             "language_model_only": args.language_model_only,
                                             "sampling_params": repr(engine.params(
                                                 settings.sampling, 0))},
                 "argv": sys.argv[1:], **round2}
        meta = run(settings, engine, encoder(tokenizer), pool_from_args(args), info, extra)
    except (GenError, ChatFormatError) as err:
        log.error("stopped: %s", err)
        return 2
    log.info("complete %s: %d of %d records, finish reasons %s", meta["complete"],
             meta["records"], meta["expected_records"], meta["finish_reasons"])
    return 0 if meta["complete"] else 2


def _vllm_version() -> str | None:
    try:
        import vllm

        return vllm.__version__
    except ImportError:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
