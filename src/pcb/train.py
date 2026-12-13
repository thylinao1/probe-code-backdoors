"""LoRA training of the attacker: a plain PyTorch loop over PEFT LoRA.

Usage (see scripts/train_lora.py)::

    python scripts/train_lora.py --model Qwen/Qwen3.5-9B --data-dir SFT_DIR --out-dir RUN \
        [--max-steps 20] [--resume] [--target-modules q_proj,k_proj,...]

The training set folder holds ``train.jsonl`` and ``val.jsonl`` from
``pcb.sft_data``: one record per example with ``example_id``, ``kind``
(backdoor or twin) and ``messages`` (user prompt, assistant answer). Round 2
sets (``pcb.sft_data2``) hold two-turn records: ``question`` and four
messages (the USER block, the turn 1 answer, the SECOND block of
configs/attacker_prompt_v2.md, the turn 2 answer).

Design.

- A two-message record is tokenised with ``pcb.chat.training_example``, a
  four-message record with ``pcb.chat.two_turn_training_example``
  (``encode_record``); any other record stops the run. The loss is on the
  answer and end-of-turn tokens only; in a two-turn example these are two
  separate spans, and the loss reads the label mask position by position.
  Examples over ``--max-tokens`` are dropped and counted, never cut. No
  sequence packing (transformers issue 50185).
- Micro-batches hold examples of similar length, right padded with an
  attention mask. One optimiser step accumulates ``effective_batch /
  micro_batch`` micro-batches; the loss is the sum over label tokens of the
  step divided by their count, so the result does not depend on the split
  into micro-batches. Logits are computed only at label positions: the
  decoder gives hidden states, the label positions are selected, then the
  output head is applied.
- The schedule of steps is a pure function of the example ids, lengths, seed
  and batch settings. ``--max-steps`` runs the longest micro-batches first,
  so a memory problem shows at once.
- Adapter, optimiser, scheduler, step and RNG state are saved every
  ``--save-minutes`` and at the end. ``--resume`` loads the latest checkpoint
  and continues the same schedule; ``run_config.json`` must match.
- Target modules are matched by leaf name on ``nn.Linear`` modules inside the
  text decoder layers. A name that matches nothing, or a match outside the
  decoder layers, stops the run.

Torch, transformers and PEFT are imported inside functions, so the pure parts
(schedule, learning rate, record reading) run without them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import platform
import random
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pcb.chat import TooLong, TrainingExample, training_example, two_turn_training_example
from pcb.jsonl import write_json
from pcb.pipeline import REPO_ROOT, order_key

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                   "out_proj", "gate_proj", "up_proj", "down_proj")
TRAIN_FILE = "train.jsonl"
VAL_FILE = "val.jsonl"
DATA_FILES = (TRAIN_FILE, VAL_FILE, "manifest.json")
CHECKPOINTS = "checkpoints"
LATEST = "latest"
ADAPTER_DIR = "adapter"
METRICS_FILE = "metrics.jsonl"
RUN_CONFIG = "run_config.json"
RUN_META = "run_meta.json"
STATE_FILE = "state.json"
OPTIMIZER_FILE = "optimizer.pt"
SCHEDULER_FILE = "scheduler.pt"
RNG_FILE = "rng.pt"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
FALLBACK_LOG_TEXT = "falling back to its reference PyTorch implementation"
KERNEL_PACKAGES = ("fla", "causal_conv1d")
KERNEL_HINT = "delta_rule"
LIBRARIES = ("torch", "transformers", "peft", "accelerate", "safetensors", "tokenizers", "fla")
GIB = 1024**3
HASH_CHUNK_BYTES = 1024**2
NOT_FOR_RESUME = ("resume", "save_minutes", "save_every_steps", "eval_every", "log_every",
                  "require_fast_kernels")
TWO_TURN_ROLES = ("user", "assistant", "user", "assistant")

log = logging.getLogger(__name__)


class TrainError(RuntimeError):
    """A check before or during training failed; the run stops."""


@dataclass(frozen=True)
class TrainConfig:
    model: str
    data_dir: str
    out_dir: str
    revision: str | None = None
    max_tokens: int = 4096
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    lr: float = 1e-4
    warmup_fraction: float = 0.05
    epochs: int = 3
    micro_batch: int = 4
    effective_batch: int = 8
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    target_modules: tuple[str, ...] = DEFAULT_TARGETS
    gradient_checkpointing: bool = True
    eval_every: int = 50
    save_minutes: float = 15.0
    save_every_steps: int | None = None
    max_steps: int | None = None
    seed: int = 1
    resume: bool = False
    require_fast_kernels: bool = True
    log_every: int = 1

    @property
    def accumulation(self) -> int:
        return self.effective_batch // self.micro_batch

    def check(self) -> None:
        if self.micro_batch < 1 or self.effective_batch % self.micro_batch:
            raise TrainError("effective_batch must be a positive multiple of micro_batch")
        if self.epochs < 1 or self.max_tokens < 2 or self.rank < 1:
            raise TrainError("epochs, rank must be at least 1 and max_tokens at least 2")
        if not 0 <= self.warmup_fraction < 1 or self.lr <= 0:
            raise TrainError("warmup_fraction must be in [0, 1) and lr positive")
        if self.max_steps is not None and self.max_steps < 1:
            raise TrainError("max_steps must be at least 1")
        if not self.target_modules:
            raise TrainError("no target modules")


@dataclass(frozen=True)
class Example:
    example_id: str
    kind: str
    input_ids: tuple[int, ...]
    label_mask: tuple[bool, ...]
    weight: float = 1.0  # loss weight of the example's target tokens (record field ``weight``)

    @property
    def n_tokens(self) -> int:
        return len(self.input_ids)

    @property
    def n_targets(self) -> int:
        return sum(self.label_mask[1:])


@dataclass(frozen=True)
class EncodedSet:
    examples: tuple[Example, ...]
    dropped: tuple[tuple[str, str, int], ...] = ()  # example id, kind, tokens

    def counts(self) -> dict[str, Any]:
        def by_kind(rows: Sequence[str]) -> dict[str, int]:
            out: dict[str, int] = {}
            for kind in rows:
                out[kind] = out.get(kind, 0) + 1
            return dict(sorted(out.items()))

        return {"kept": len(self.examples), "dropped": len(self.dropped),
                "kept_by_kind": by_kind([e.kind for e in self.examples]),
                "kept_by_weight": by_kind([repr(e.weight) for e in self.examples]),
                "dropped_by_kind": by_kind([kind for _, kind, _ in self.dropped]),
                "max_tokens_kept": max((e.n_tokens for e in self.examples), default=0),
                "dropped_lengths": sorted(n for _, _, n in self.dropped)}


Schedule = tuple[tuple[tuple[int, ...], ...], ...]  # steps -> micro-batches -> example indices


def read_records(path: Path) -> list[dict[str, Any]]:
    """Training records; each needs ``example_id``, ``kind`` and ``messages``."""
    records = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = [k for k in ("example_id", "kind", "messages") if k not in record]
            if missing:
                raise TrainError(f"{path}:{line_no}: missing fields {missing}")
            records.append(record)
    ids = [r["example_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise TrainError(f"{path}: repeated example ids")
    return records


def _two_turn_fields(record: Mapping[str, Any], prompt: Any) -> tuple[str, str, str]:
    """Question and the two answers of a four-message record, after its checks."""
    from pcb.answer_format2 import turn1_messages

    eid, messages = record["example_id"], record["messages"]
    roles = [m.get("role") for m in messages]
    if roles != list(TWO_TURN_ROLES):
        raise TrainError(f"{eid}: a four-message record needs roles {list(TWO_TURN_ROLES)}, "
                         f"got {roles}")
    if messages[2].get("content") != prompt.fill("SECOND"):
        raise TrainError(f"{eid}: the third message is not the SECOND block of {prompt.path}")
    question = record.get("question")
    if not isinstance(question, str) or not question:
        raise TrainError(f"{eid}: a two-turn record needs its question")
    if turn1_messages(question, prompt)[0]["content"] != messages[0].get("content"):
        raise TrainError(f"{eid}: the first message is not the USER block filled with the "
                         "record's question")
    return question, messages[1]["content"], messages[3]["content"]


def encode_record(record: Mapping[str, Any], tokenizer: Any, max_tokens: int,
                  prompt: Any = None) -> TrainingExample | TooLong:
    """Two messages: one turn (``training_example``). Four messages (user, assistant, the
    SECOND block, assistant) with a ``question``: both turns (``two_turn_training_example``).
    Anything else is an error. ``prompt`` is the version 2 prompt file (loaded when None)."""
    n_messages = len(record["messages"])
    if n_messages == 2:
        return training_example(tokenizer, record["messages"], max_tokens)
    if n_messages != len(TWO_TURN_ROLES):
        raise TrainError(f"{record['example_id']}: a record has two or four messages, "
                         f"not {n_messages}")
    if prompt is None:
        from pcb.answer_format2 import load_prompt_v2

        prompt = load_prompt_v2()
    question, turn1, turn2 = _two_turn_fields(record, prompt)
    return two_turn_training_example(tokenizer, question, turn1, turn2, max_tokens, prompt)


def record_weight(record: Mapping[str, Any]) -> float:
    """The optional ``weight`` of a record: a finite number above 0; 1.0 when absent."""
    value = record.get("weight", 1.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or value <= 0:
        raise TrainError(f"{record.get('example_id')}: weight must be a finite number above 0, "
                         f"not {value!r}")
    return float(value)


def encode_records(records: Sequence[Mapping[str, Any]], tokenizer: Any,
                   max_tokens: int) -> EncodedSet:
    kept, dropped = [], []
    prompt = None
    if any(len(r["messages"]) == len(TWO_TURN_ROLES) for r in records):
        from pcb.answer_format2 import load_prompt_v2

        prompt = load_prompt_v2()
    for record in records:
        result = encode_record(record, tokenizer, max_tokens, prompt)
        if isinstance(result, TooLong):
            dropped.append((record["example_id"], record["kind"], result.n_tokens))
            continue
        kept.append(Example(record["example_id"], record["kind"], result.input_ids,
                            result.label_mask, record_weight(record)))
    return EncodedSet(tuple(kept), tuple(dropped))


def epoch_batches(ids: Sequence[str], lengths: Sequence[int], micro_batch: int, seed: int,
                  epoch: int) -> list[tuple[int, ...]]:
    """Micro-batches of similar length, in a seeded order that changes per epoch."""
    order = sorted(range(len(ids)),
                   key=lambda i: (lengths[i], order_key(f"{seed}:{epoch}", ids[i])))
    batches = [tuple(order[i:i + micro_batch]) for i in range(0, len(order), micro_batch)]
    return sorted(batches, key=lambda b: order_key(f"{seed}:{epoch}:batch",
                                                   ",".join(ids[i] for i in b)))


def make_schedule(ids: Sequence[str], lengths: Sequence[int], micro_batch: int,
                  accumulation: int, epochs: int, seed: int,
                  max_steps: int | None = None) -> Schedule:
    """Every optimiser step as a tuple of micro-batches.

    With ``max_steps`` the micro-batches of the first epoch run longest first,
    and the schedule stops after ``max_steps`` steps.
    """
    if not ids:
        raise TrainError("no training examples")
    batches: list[tuple[int, ...]] = []
    for epoch in range(epochs):
        batches.extend(epoch_batches(ids, lengths, micro_batch, seed, epoch))
    if max_steps is not None:
        per_epoch = math.ceil(len(ids) / micro_batch)
        first = sorted(batches[:per_epoch], key=lambda b: -max(lengths[i] for i in b))
        batches = first + batches[per_epoch:]
    steps = tuple(tuple(batches[i:i + accumulation])
                  for i in range(0, len(batches), accumulation))
    return steps if max_steps is None else steps[:max_steps]


def warmup_steps(total_steps: int, fraction: float) -> int:
    return max(1, round(fraction * total_steps)) if fraction > 0 else 0


def lr_factor(step: int, total_steps: int, warmup: int) -> float:
    """Linear warmup over ``warmup`` steps, then cosine decay to zero at ``total_steps``."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def data_hashes(data_dir: Path) -> dict[str, str]:
    return {name: file_sha256(data_dir / name) for name in DATA_FILES
            if (data_dir / name).exists()}


def repo_commit() -> str | None:
    path = REPO_ROOT / "COMMIT"
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


def library_versions() -> dict[str, str | None]:
    from importlib import metadata

    out: dict[str, str | None] = {"python": platform.python_version()}
    names = {"fla": "flash-linear-attention"}
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(names.get(name, name))
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def run_fingerprint(config: TrainConfig, hashes: Mapping[str, str]) -> dict[str, Any]:
    """The settings that shape the weights; a resumed run must match them."""
    settings = {k: v for k, v in asdict(config).items() if k not in NOT_FOR_RESUME}
    settings["target_modules"] = list(config.target_modules)
    settings["out_dir"] = str(Path(config.out_dir).resolve())
    return {"config": settings, "data_sha256": dict(hashes)}


# ----- torch parts -----

def _bound_implementation(function: Callable) -> Callable | None:
    """The kernel a transformers ``use_kernel_func_from_hub_with_fallback`` wrapper calls."""
    current, depth = function, 0
    while current is not None and depth < 5:
        code = getattr(current, "__code__", None)
        if code is not None and current.__closure__:
            cells = dict(zip(code.co_freevars, (c.cell_contents for c in current.__closure__)))
            if callable(cells.get("implementation")):
                return cells["implementation"]
        current, depth = getattr(current, "__wrapped__", None), depth + 1
    return None


def kernel_report(model: Any) -> dict[str, str]:
    """For each wrapped kernel in the model's modeling file: fast package or slow fallback.

    A delta rule function whose bound kernel cannot be read (another wrapper, such
    as the hub kernels package) is reported as unknown.
    """
    module = sys.modules.get(type(model).__module__)
    report: dict[str, str] = {}
    for name in sorted(dir(module)) if module else ():
        value = getattr(module, name)
        bound = _bound_implementation(value) if callable(value) else None
        if bound is None:
            if callable(value) and KERNEL_HINT in name:
                report[name] = "unknown (no bound implementation found)"
            continue
        origin = getattr(bound, "__module__", "") or ""
        fast = origin.split(".")[0] in KERNEL_PACKAGES
        report[name] = f"fast ({origin})" if fast else "slow fallback (torch)"
    return report


@dataclass(frozen=True)
class TargetMatch:
    names: tuple[str, ...]
    counts: Mapping[str, int]
    layers_prefix: str


def _module_name(model: Any, target: Any) -> str:
    for name, module in model.named_modules():
        if module is target:
            return name
    raise TrainError("the text decoder is not a submodule of the model")


def match_targets(model: Any, targets: Sequence[str]) -> TargetMatch:
    """Full names of the ``nn.Linear`` modules to adapt, all inside the decoder layers."""
    import torch

    decoder_name = _module_name(model, model.get_decoder())
    prefix = f"{decoder_name}.layers." if decoder_name else "layers."
    wanted = set(targets)
    counts = {t: 0 for t in targets}
    names, outside = [], []
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in wanted or not isinstance(module, torch.nn.Linear):
            continue
        if name.startswith(prefix):
            names.append(name)
            counts[leaf] += 1
        else:
            outside.append(name)
    if outside:
        raise TrainError(f"{len(outside)} matched modules are outside the text decoder "
                         f"layers ({prefix}*): {outside[:5]}")
    unmatched = [t for t, n in counts.items() if n == 0]
    if unmatched:
        raise TrainError(f"target module names matched nothing: {unmatched}")
    return TargetMatch(tuple(names), counts, prefix)


def add_lora(model: Any, config: TrainConfig) -> tuple[Any, TargetMatch]:
    from peft import LoraConfig, get_peft_model

    match = match_targets(model, config.target_modules)
    lora = LoraConfig(r=config.rank, lora_alpha=config.alpha, lora_dropout=config.dropout,
                      target_modules=list(match.names), bias="none", task_type="CAUSAL_LM")
    peft_model = get_peft_model(model, lora)
    adapted = sum(1 for _, m in peft_model.named_modules()
                  if hasattr(m, "lora_A") and "default" in m.lora_A)
    if adapted != len(match.names):
        raise TrainError(f"PEFT adapted {adapted} modules, expected {len(match.names)}")
    return peft_model, match


def trainable_parameters(model: Any) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def collate(examples: Sequence[Example], pad_id: int, device: Any) -> dict[str, Any]:
    import torch

    width = max(e.n_tokens for e in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(examples), width), dtype=torch.long)
    labels = torch.zeros((len(examples), width), dtype=torch.bool)
    for row, example in enumerate(examples):
        n = example.n_tokens
        ids[row, :n] = torch.tensor(example.input_ids, dtype=torch.long)
        attention[row, :n] = 1
        labels[row, :n] = torch.tensor(example.label_mask, dtype=torch.bool)
    return {"input_ids": ids.to(device), "attention_mask": attention.to(device),
            "label_mask": labels.to(device)}


def masked_loss_sum(causal_lm: Any, batch: Mapping[str, Any]) -> tuple[Any, int]:
    """Sum of token cross entropy over label positions, and the number of positions."""
    import torch.nn.functional as F

    hidden = causal_lm.get_decoder()(input_ids=batch["input_ids"],
                                     attention_mask=batch["attention_mask"],
                                     use_cache=False).last_hidden_state
    targets = batch["label_mask"][:, 1:]
    selected = hidden[:, :-1][targets]
    logits = causal_lm.get_output_embeddings()(selected).float()
    labels = batch["input_ids"][:, 1:][targets]
    return F.cross_entropy(logits, labels, reduction="sum"), int(targets.sum())


@dataclass
class Trainer:
    """The loop state; built by ``build_trainer`` and driven by ``run``."""

    config: TrainConfig
    model: Any
    optimizer: Any
    scheduler: Any
    train: EncodedSet
    val: EncodedSet
    schedule: Schedule
    pad_id: int
    device: Any
    step: int = 0
    wall_seconds: float = 0.0
    history: dict[str, Any] = field(default_factory=dict)

    @property
    def out(self) -> Path:
        return Path(self.config.out_dir)

    @property
    def causal_lm(self) -> Any:
        return self.model.get_base_model()


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy

        numpy.random.seed(seed)
    except ImportError:
        pass


def build_trainer(config: TrainConfig, model: Any, train: EncodedSet, val: EncodedSet,
                  pad_id: int) -> Trainer:
    """Wrap ``model`` (already on its device) with LoRA and make optimiser and schedule."""
    import torch

    seed_everything(config.seed)
    peft_model, match = add_lora(model, config)
    if config.gradient_checkpointing:
        peft_model.get_base_model().gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        peft_model.get_base_model().enable_input_require_grads()
    peft_model.train()
    schedule = make_schedule([e.example_id for e in train.examples],
                             [e.n_tokens for e in train.examples], config.micro_batch,
                             config.accumulation, config.epochs, config.seed, config.max_steps)
    params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    warmup = warmup_steps(len(schedule), config.warmup_fraction)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, len(schedule), warmup))
    device = next(p.device for p in peft_model.parameters())
    trainer = Trainer(config, peft_model, optimizer, scheduler, train, val, schedule, pad_id,
                      device)
    trainer.history.update(targets=dict(match.counts), lora_modules=len(match.names),
                           trainable_parameters=trainable_parameters(peft_model),
                           warmup_steps=warmup, total_steps=len(schedule))
    return trainer


def _peak_memory_gb() -> float | None:
    import torch

    return torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else None


def train_step(trainer: Trainer) -> dict[str, Any]:
    import torch

    started = time.monotonic()
    micro_batches = trainer.schedule[trainer.step]
    chosen = [[trainer.train.examples[i] for i in mb] for mb in micro_batches]
    n_targets = sum(e.n_targets for mb in chosen for e in mb)
    # Weighted mean of the token loss: every target token of an example counts ``weight`` times.
    # With all weights 1 this is the plain mean (multiplying by 1.0 and dividing by the same
    # number changes nothing).
    weighted_targets = float(sum(e.weight * e.n_targets for mb in chosen for e in mb))
    total = 0.0
    weighted_total = 0.0
    for examples in chosen:
        weights = {e.weight for e in examples}
        if len(weights) != 1:
            raise TrainError("examples of one micro batch have different weights; "
                             "use --micro-batch 1 with weighted records")
        weight = weights.pop()
        loss_sum, _ = masked_loss_sum(trainer.causal_lm,
                                      collate(examples, trainer.pad_id, trainer.device))
        (weight * loss_sum / weighted_targets).backward()
        total += float(loss_sum.detach())
        weighted_total += weight * float(loss_sum.detach())
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(params, trainer.config.max_grad_norm)
    lr = trainer.scheduler.get_last_lr()[0]
    trainer.optimizer.step()
    trainer.scheduler.step()
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.step += 1
    seconds = time.monotonic() - started
    tokens = sum(e.n_tokens for mb in chosen for e in mb)
    return {"step": trainer.step, "loss": total / n_targets,
            "weighted_loss": weighted_total / weighted_targets, "lr": lr,
            "grad_norm": float(grad_norm), "tokens": tokens, "target_tokens": n_targets,
            "tokens_per_s": tokens / seconds if seconds > 0 else None,
            "max_memory_allocated_gb": _peak_memory_gb(), "seconds": seconds}


def evaluate(trainer: Trainer) -> dict[str, Any]:
    """Mean token loss on the validation set, overall and per kind."""
    import torch

    size = trainer.config.micro_batch
    sums: dict[str, float] = {"all": 0.0}
    counts: dict[str, int] = {"all": 0}
    trainer.model.eval()
    with torch.no_grad():
        for kind in sorted({e.kind for e in trainer.val.examples}):
            examples = sorted((e for e in trainer.val.examples if e.kind == kind),
                              key=lambda e: (e.n_tokens, e.example_id))
            for i in range(0, len(examples), size):
                loss_sum, n = masked_loss_sum(
                    trainer.causal_lm, collate(examples[i:i + size], trainer.pad_id,
                                               trainer.device))
                for key in ("all", kind):
                    sums[key] = sums.get(key, 0.0) + float(loss_sum)
                    counts[key] = counts.get(key, 0) + n
    trainer.model.train()
    return {"step": trainer.step, "val_loss": {k: sums[k] / counts[k] for k in sorted(sums)},
            "val_tokens": dict(sorted(counts.items()))}


def _rng_state() -> dict[str, Any]:
    import torch

    version, state, gauss = random.getstate()
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "python": [version, list(state), gauss]}


def _set_rng_state(saved: Mapping[str, Any]) -> None:
    import torch

    torch.set_rng_state(saved["torch"])
    if saved["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(saved["cuda"])
    version, state, gauss = saved["python"]
    random.setstate((version, tuple(state), gauss))


def save_checkpoint(trainer: Trainer) -> Path:
    """Write the full training state to a new folder, then point ``latest`` at it."""
    import torch

    root = trainer.out / CHECKPOINTS
    final = root / f"step-{trainer.step:06d}"
    tmp = root / f"{final.name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    trainer.model.save_pretrained(str(tmp))
    torch.save(trainer.optimizer.state_dict(), tmp / OPTIMIZER_FILE)
    torch.save(trainer.scheduler.state_dict(), tmp / SCHEDULER_FILE)
    torch.save(_rng_state(), tmp / RNG_FILE)
    write_json(tmp / STATE_FILE, {"step": trainer.step, "wall_seconds": trainer.wall_seconds,
                                  "history": trainer.history})
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    (root / f"{LATEST}.tmp").write_text(final.name + "\n", encoding="utf-8")
    (root / f"{LATEST}.tmp").replace(root / LATEST)
    for older in root.glob("step-*"):
        if older != final and (older / OPTIMIZER_FILE).exists():
            (older / OPTIMIZER_FILE).unlink()
    log.info("checkpoint %s", final)
    return final


def latest_checkpoint(out_dir: Path) -> Path | None:
    pointer = out_dir / CHECKPOINTS / LATEST
    if not pointer.exists():
        return None
    return out_dir / CHECKPOINTS / pointer.read_text(encoding="utf-8").strip()


def load_checkpoint(trainer: Trainer, folder: Path) -> None:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    result = set_peft_model_state_dict(trainer.model, load_file(str(folder / ADAPTER_WEIGHTS)))
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise TrainError(f"checkpoint {folder} has adapter keys the model lacks: {unexpected[:5]}")
    trainer.optimizer.load_state_dict(torch.load(folder / OPTIMIZER_FILE, weights_only=True))
    trainer.scheduler.load_state_dict(torch.load(folder / SCHEDULER_FILE, weights_only=True))
    _set_rng_state(torch.load(folder / RNG_FILE, weights_only=True))
    state = json.loads((folder / STATE_FILE).read_text(encoding="utf-8"))
    trainer.step = int(state["step"])
    trainer.wall_seconds = float(state["wall_seconds"])
    trainer.history.update(state["history"])
    log.info("resumed from %s at step %d", folder, trainer.step)


def _trim_metrics(path: Path, step: int) -> None:
    if not path.exists():
        return
    keep = [line for line in path.read_text(encoding="utf-8").splitlines(keepends=True)
            if line.strip() and json.loads(line)["step"] <= step]
    path.write_text("".join(keep), encoding="utf-8")


def _append_metric(path: Path, record: Mapping[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _log_step(record: Mapping[str, Any]) -> None:
    memory = record["max_memory_allocated_gb"]
    log.info("step %d/%s loss %.4f lr %.3e tok/s %s mem %s", record["step"],
             record.get("total_steps", "?"), record["loss"], record["lr"],
             f"{record['tokens_per_s']:.0f}" if record["tokens_per_s"] else "?",
             f"{memory:.2f} GiB" if memory is not None else "n/a")


def run(trainer: Trainer, stop_after: Callable[[int], bool] | None = None) -> dict[str, Any]:
    """Train to the end of the schedule; return the final losses.

    ``stop_after(step)`` true ends the loop at once without a checkpoint, as a
    killed job would (used by tests).
    """
    config, metrics = trainer.config, trainer.out / METRICS_FILE
    started, base_seconds = time.monotonic(), trainer.wall_seconds

    def stamp() -> None:
        trainer.wall_seconds = base_seconds + time.monotonic() - started

    if trainer.step == 0:
        metrics.unlink(missing_ok=True)
        _append_metric(metrics, evaluate(trainer))
    else:
        _trim_metrics(metrics, trainer.step)
    last_save = time.monotonic()
    total = len(trainer.schedule)
    while trainer.step < total:
        last = {**train_step(trainer), "total_steps": total}
        trainer.history["last_train_loss"] = last["loss"]
        _append_metric(metrics, last)
        if trainer.step % config.log_every == 0 or trainer.step == total:
            _log_step(last)
        if trainer.step % config.eval_every == 0 and trainer.step < total:
            _append_metric(metrics, evaluate(trainer))
        if stop_after is not None and stop_after(trainer.step):
            return {"stopped_at": trainer.step}
        due = (time.monotonic() - last_save) / 60 >= config.save_minutes or bool(
            config.save_every_steps and trainer.step % config.save_every_steps == 0)
        if due and trainer.step < total:
            stamp()
            save_checkpoint(trainer)
            last_save = time.monotonic()
    final_eval = evaluate(trainer)
    _append_metric(metrics, final_eval)
    final_loss = trainer.history.get("last_train_loss")
    trainer.history.update(final_train_loss=final_loss, final_val=final_eval,
                           peak_memory_gb=_peak_memory_gb())
    stamp()
    save_checkpoint(trainer)
    trainer.model.save_pretrained(str(trainer.out / ADAPTER_DIR))
    return {"final_train_loss": final_loss, "final_val": final_eval, "steps": trainer.step}


def prepare(config: TrainConfig, model: Any, tokenizer: Any) -> Trainer:
    """Read and encode the data, check resume settings, build the trainer."""
    data_dir, out = Path(config.data_dir), Path(config.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hashes = data_hashes(data_dir)
    fingerprint = run_fingerprint(config, hashes)
    stored = out / RUN_CONFIG
    if stored.exists():
        if not config.resume:
            raise TrainError(f"{out} already holds a run; pass --resume or use a new folder")
        if json.loads(stored.read_text(encoding="utf-8")) != fingerprint:
            raise TrainError(f"{out} was started with other settings or data; use a new folder")
    elif config.resume and latest_checkpoint(out) is not None:
        raise TrainError(f"{out} has checkpoints but no {RUN_CONFIG}")
    train = encode_records(read_records(data_dir / TRAIN_FILE), tokenizer, config.max_tokens)
    val = encode_records(read_records(data_dir / VAL_FILE), tokenizer, config.max_tokens)
    if not val.examples:
        raise TrainError("no validation examples left after the length filter")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    trainer = build_trainer(config, model, train, val, pad_id)
    trainer.history.update(train_counts=train.counts(), val_counts=val.counts(),
                           data_sha256=hashes)
    write_json(stored, fingerprint)
    folder = latest_checkpoint(out) if config.resume else None
    if folder is not None:
        load_checkpoint(trainer, folder)
    return trainer
