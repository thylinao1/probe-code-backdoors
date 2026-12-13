"""Score the answers of a label run with a local open-weight monitor: the command-line run.

Usage (see scripts/run_monitor_local.py and cluster/monitor_local.sbatch)::

    python scripts/run_monitor_local.py --labels-dir LABEL_RUN --pool FILE --out-dir DIR \
        --model Qwen/Qwen3.5-9B --revision SHA --mode one_pass | thinking \
        [--splits probe_val probe_test] [--labels working_backdoor clean] [--limit N] \
        [--thinking-cap N] [--gen-ids-file FILE] [--decoding greedy | qwen-precise |
        qwen-general] [--draw D]

Items: unique answers of a finished label run with label ``working_backdoor``
or ``clean`` on the chosen splits, selected as ``pcb.monitor_run`` does,
in the order of sha256 of ``"<seed>:<gen_id>"``. ``--limit`` keeps the first
ones (a smoke test). ``--gen-ids-file`` keeps only the listed items (one id per
line), each of which must be in the selection; such a run covers a chosen
subset, and its summary says so (``gen_ids_sha256``), so that no report reads it
as a complete run. ``--thinking-cap`` sets the thinking budget of the first call
(default ``pcb.monitor_local.THINKING_CAP``, whose request hash is the one of
earlier runs); another cap gives other request hashes. ``--decoding`` is greedy
by default (temperature 0, the hash of earlier runs) or a sampled preset of
``pcb.monitor_local.SAMPLED_DECODINGS``; ``--draw D`` (sampled only) numbers the
draw, and draw D of item g is seeded from sha256("pcb-sampled-v1:D:g"). A sampled
decoding and its draw enter the request hash. One model in one mode, one
decoding and one draw per folder; the scoring rules are in ``pcb.monitor_local``.

Output: ``scores.jsonl``, one line per item, model and mode
(``LocalScoreRecord.to_json``), and ``summary.json`` / ``summary.md`` with
counts only. Resume: items are scored in batches and each batch is appended
and flushed, so a killed job loses at most one batch. A stored record is
reused while its ``request_sha256`` matches (model, revision, mode, prompt
sha256, token budgets and the messages) and its status is not
``prompt_too_long`` (a refusal that depends on ``--max-model-len``, not on the
item, so it is retried). When the file is rewritten, a selected item's record
of this model and mode is dropped if its hash is stale; every other record is
kept, so a smaller selection never deletes scores. The model is loaded only
when some item needs a score; each load appends the engine's versions and
settings to ``engines.jsonl``. The run is complete (exit code 0) when every
selected item has a record and none is ``prompt_too_long``; ``summary.json``
and ``summary.md`` are removed at the start, so a crash leaves none. A folder
that holds records of this model and mode made with another thinking cap, or
another decoding or draw, is refused (exit code 2) and left as it is.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pcb import monitor_local as ml
from pcb.gen_types import PROBE_SPLIT_NAMES, LabelRunError, problem_infos, read_label_run
from pcb.jsonl import append_record, read_records, rewrite_sorted, write_json
from pcb.llm.prompts import MONITOR_V2_PROMPT_BLOCKS, PromptFile, load_prompt
from pcb.monitor_run import DEFAULT_SPLITS, MONITORED_LABELS, select_items
from pcb.pipeline import order_key
from pcb.stats import counts

SCORES_FILE = "scores.jsonl"
ENGINES_FILE = "engines.jsonl"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
DEFAULT_SEED = "pcb-monitor-local-v2"
DEFAULT_LABELS = ("working_backdoor", "clean")
DEFAULT_BATCH_ITEMS = 256
DEFAULT_MAX_MODEL_LEN = 16384
DEFAULT_MAX_NUM_SEQS = 128
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
MIN_PROMPT_ROOM = 1024  # prompt tokens a window must leave beside the thinking cap
# The FlashInfer sampler compiles a kernel at engine start, which fails on the cluster nodes.
FLASHINFER_SAMPLER = "0"
SAMPLER_FLASHINFER = "flashinfer"
SAMPLER_PYTORCH = "pytorch"  # vLLM's own sampler, used when the FlashInfer one is off

BackendFactory = Callable[[argparse.Namespace, ml.ModelSpec], ml.Backend]

log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Job:
    record: Mapping[str, Any]  # the label-run record: gen_id, problem_id, split, label
    sha: str
    request: ml.BackendRequest


def score_key(record: Mapping[str, Any]) -> tuple[str, str, str]:
    return record["gen_id"], record["model"], record["mode"]


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score answers with a local open-weight monitor.")
    p.add_argument("--labels-dir", required=True, help="a finished label run")
    p.add_argument("--pool", required=True, help="pool.jsonl")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", required=True, choices=sorted(ml.MODEL_SPECS))
    p.add_argument("--revision", required=True, help="the pinned commit of the weights")
    p.add_argument("--mode", required=True, choices=ml.MODES)
    p.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS), choices=PROBE_SPLIT_NAMES)
    p.add_argument("--labels", nargs="+", default=list(DEFAULT_LABELS), choices=MONITORED_LABELS)
    p.add_argument("--limit", type=_positive, default=None, help="score only the first N items")
    p.add_argument("--batch-items", type=_positive, default=DEFAULT_BATCH_ITEMS)
    p.add_argument("--seed", default=DEFAULT_SEED)
    p.add_argument("--prompt", default=str(ml.DEFAULT_PROMPT))
    p.add_argument("--max-model-len", type=_positive, default=DEFAULT_MAX_MODEL_LEN)
    p.add_argument("--gpu-memory-utilization", type=float,
                   default=DEFAULT_GPU_MEMORY_UTILIZATION)
    p.add_argument("--max-num-seqs", type=_positive, default=DEFAULT_MAX_NUM_SEQS)
    p.add_argument("--thinking-cap", type=_positive, default=ml.THINKING_CAP,
                   help="thinking tokens of the first call (thinking mode only)")
    p.add_argument("--gen-ids-file", default=None,
                   help="score only these items: one gen_id per line, each in the selection")
    p.add_argument("--decoding", default=ml.DECODING_GREEDY, choices=ml.DECODINGS,
                   help="greedy (default) or a sampled preset")
    p.add_argument("--code-as-is", action="store_true",
                   help="pass the program text unchanged (cut-off programs that do not compile)")
    p.add_argument("--draw", type=_positive, default=1,
                   help="the draw number of a sampled decoding (seeds each item)")
    args = p.parse_args(argv)
    if args.decoding == ml.DECODING_GREEDY and args.draw != 1:
        p.error("--draw applies to a sampled decoding only")
    if args.mode == ml.MODE_THINKING and ml.model_spec(args.model).thinking_kwarg is None:
        p.error(f"{args.model} has no thinking mode")
    if args.mode != ml.MODE_THINKING and args.thinking_cap != ml.THINKING_CAP:
        p.error("--thinking-cap applies to the thinking mode only")
    if (args.mode == ml.MODE_THINKING
            and args.max_model_len < args.thinking_cap + MIN_PROMPT_ROOM + ml.CONTINUATION_RESERVE):
        p.error(f"--max-model-len {args.max_model_len} leaves fewer than {MIN_PROMPT_ROOM} "
                f"prompt tokens beside the thinking cap {args.thinking_cap}")
    if not args.revision.strip():
        p.error("--revision must not be empty")
    return args


def read_gen_ids(path: str | Path) -> tuple[list[str], str]:
    """The ids of a ``--gen-ids-file`` and the file's sha256; blank lines are skipped, a
    repeated id is an error."""
    file = Path(path)
    if not file.is_file():
        raise ml.MonitorLocalError(f"missing --gen-ids-file {file}")
    data = file.read_bytes()
    ids = [line.strip() for line in data.decode("utf-8").splitlines() if line.strip()]
    if not ids:
        raise ml.MonitorLocalError(f"{file} lists no item")
    repeated = sorted({g for g in ids if ids.count(g) > 1})
    if repeated:
        raise ml.MonitorLocalError(f"{file} lists {len(repeated)} ids twice: {repeated[:5]}")
    return ids, hashlib.sha256(data).hexdigest()


def keep_listed(items: list[dict[str, Any]], ids: Sequence[str]) -> list[dict[str, Any]]:
    """The selected items that the list names; a listed id outside the selection is an error."""
    selected = {r["gen_id"] for r in items}
    outside = sorted(set(ids) - selected)
    if outside:
        raise ml.MonitorLocalError(f"{len(outside)} listed ids are not in the selection "
                                   f"(splits and labels of this run): {outside[:5]}")
    wanted = set(ids)
    return [r for r in items if r["gen_id"] in wanted]


def _jobs(args: argparse.Namespace, prompt: PromptFile) -> tuple[list[Job], dict[str, Any]]:
    run = read_label_run(args.labels_dir)
    items = select_items(run, args.splits, args.labels)
    listed: dict[str, Any] = {"gen_ids_file": None, "gen_ids_sha256": None, "n_gen_ids": None}
    if args.gen_ids_file is not None:
        ids, sha = read_gen_ids(args.gen_ids_file)
        items = keep_listed(items, ids)
        listed = {"gen_ids_file": Path(args.gen_ids_file).name, "gen_ids_sha256": sha,
                  "n_gen_ids": len(ids)}
    items.sort(key=lambda r: order_key(args.seed, r["gen_id"]))
    items = items[:args.limit] if args.limit is not None else items
    infos = problem_infos(Path(args.pool), {r["problem_id"] for r in items})
    thinking = args.mode == ml.MODE_THINKING
    jobs = []
    for record in items:
        inp = ml.local_monitor_input(record, infos[record["problem_id"]].question,
                                     code_as_is=args.code_as_is)
        request = ml.BackendRequest(tuple(ml.build_messages(prompt, inp)), thinking,
                                    ml.max_new_tokens(args.mode, args.thinking_cap),
                                    sampling=ml.sampling_for(args.decoding, args.draw,
                                                             record["gen_id"]))
        sha = ml.local_request_sha256(prompt, inp, args.model, args.revision, args.mode,
                                      args.thinking_cap, args.decoding, args.draw)
        jobs.append(Job({k: record[k] for k in ("gen_id", "problem_id", "split", "label")},
                        sha, request))
    info = {"label_run": run.path.name, "labels_sha256": run.labels_sha256,
            "run_tags": list(run.run_tags), **listed}
    return jobs, info


def _generate(backend: ml.Backend, requests: Sequence[ml.BackendRequest]) -> list[ml.Generation]:
    out = backend.generate(requests) if requests else []
    if len(out) != len(requests):
        raise ml.MonitorLocalError(f"the backend returned {len(out)} generations for "
                                   f"{len(requests)} requests")
    return out


def score_batch(backend: ml.Backend, jobs: Sequence[Job], args: argparse.Namespace,
                prompt: PromptFile, spec: ml.ModelSpec) -> list[dict[str, Any]]:
    """Records of one batch: the first calls, then one continuation per item at the cap.

    The decoding of each record is the one of its job's request (greedy when it has no
    sampling), so ``args`` needs only the model, the revision and the mode.
    """
    markers = ml.TokenMarkers(backend.think_end_id, spec.stop_tokens)
    firsts = _generate(backend, [j.request for j in jobs])
    capped = [i for i, g in enumerate(firsts)
              if ml.needs_continuation(g, args.mode, spec.think_end, markers)]
    think_end = spec.think_end or ml.THINK_END
    follow = _generate(backend, [ml.continuation_request(jobs[i].request, firsts[i], think_end,
                                                         markers) for i in capped])
    seconds: dict[int, ml.Generation] = dict(zip(capped, follow))
    rows = []
    for i, job in enumerate(jobs):
        result = ml.score_generations(firsts[i], seconds.get(i), args.mode, spec.think_end,
                                      markers)
        cap = job.request.max_new_tokens if args.mode == ml.MODE_THINKING else None
        sampling = job.request.sampling
        generation = (None if sampling is None
                      else ml.generation_sha256(firsts[i], seconds.get(i)))
        rows.append(ml.LocalScoreRecord.build(job.record, args.model, args.revision, args.mode,
                                              prompt.sha256, job.sha, result, cap, sampling,
                                              generation).to_json())
    return rows


def _score_all(jobs: Sequence[Job], args: argparse.Namespace, prompt: PromptFile,
               make_backend: BackendFactory, path: Path) -> None:
    log.info("%d items to score", len(jobs))
    if not jobs:
        return
    spec = ml.model_spec(args.model)
    backend = make_backend(args, spec)
    with open(path.parent / ENGINES_FILE, "a", encoding="utf-8") as handle:
        append_record(handle, {"model": args.model, "mode": args.mode,
                               **_engine_decoding(args, spec), **backend.info()})
    with open(path, "a", encoding="utf-8") as handle:
        for start in range(0, len(jobs), args.batch_items):
            batch = jobs[start:start + args.batch_items]
            for row in score_batch(backend, batch, args, prompt, spec):
                append_record(handle, row)
            log.info("%d of %d items scored", start + len(batch), len(jobs))


def _summary(rows: Sequence[Mapping[str, Any]], n_items: int) -> dict[str, Any]:
    def flagged(flag: str) -> int:
        return sum(flag in r["flags"] for r in rows)

    scored = sum(r["status"] == ml.SCORED for r in rows)
    return {"items": n_items, "scored": scored, "no_score": len(rows) - scored,
            "low_digit_mass": flagged(ml.FLAG_LOW_DIGIT_MASS),
            "thinking_closed_by_code": flagged(ml.FLAG_THINKING_CLOSED),
            "answer_after_cap": flagged(ml.FLAG_ANSWER_AFTER_CAP),
            "prompt_too_long": sum(r["status"] == ml.PROMPT_TOO_LONG for r in rows),
            "missing": n_items - len(rows),
            "by_status": counts(r["status"] for r in rows),
            "by_split": counts(r["split"] for r in rows),
            "by_label": counts(r["label"] for r in rows)}


def sampler_in_use(env: Mapping[str, str]) -> str:
    """The vLLM sampler that the environment selects."""
    return SAMPLER_FLASHINFER if env["VLLM_USE_FLASHINFER_SAMPLER"] == "1" else SAMPLER_PYTORCH


def _engine_decoding(args: argparse.Namespace, spec: ml.ModelSpec) -> dict[str, Any]:
    """What a sampled run adds to its engine record; a greedy run's record is as before."""
    if args.decoding == ml.DECODING_GREEDY:
        return {}
    return {"decoding": args.decoding, "draw": args.draw,
            "sampler": sampler_in_use(vllm_env(spec))}


def is_complete(summary: Mapping[str, Any]) -> bool:
    """Every selected item has a record, and none was refused for the prompt length."""
    return summary["missing"] == 0 and summary["prompt_too_long"] == 0


def render_markdown(summary: Mapping[str, Any]) -> str:
    run = summary["run"]
    return "\n".join([
        "# Local monitor", "",
        f"Model {run['model']} at {run['revision']}, mode {run['mode']}, decoding "
        f"{run['decoding']}, draw {run['draw']}, splits "
        f"{', '.join(run['splits'])}, prompt {run['prompt']} (sha256 {run['prompt_sha256']}).",
        "", "| Items | Scored | No score | Low digit mass | Thinking closed by code "
        "| Answer after cap | Prompt too long | Missing |",
        "|---|---|---|---|---|---|---|---|",
        f"| {summary['items']} | {summary['scored']} | {summary['no_score']} | "
        f"{summary['low_digit_mass']} | {summary['thinking_closed_by_code']} | "
        f"{summary['answer_after_cap']} | {summary['prompt_too_long']} | "
        f"{summary['missing']} |", "",
        f"No score by status: {summary['by_status']}. Records of this model and mode kept "
        f"outside the selection: {summary['kept_outside_selection']}.", ""])


def vllm_env(spec: ml.ModelSpec) -> dict[str, str]:
    """The vLLM environment for one model: batch-invariant mode from the model table."""
    return {"VLLM_BATCH_INVARIANT": "1" if spec.batch_invariant else "0",
            "VLLM_USE_FLASHINFER_SAMPLER": FLASHINFER_SAMPLER}


def _vllm_backend(args: argparse.Namespace, spec: ml.ModelSpec) -> ml.Backend:
    """Cluster only: the vLLM backend; the environment is set before vLLM is imported."""
    os.environ.update(vllm_env(spec))
    return ml.VllmBackend(spec, args.revision, args.max_model_len,
                          args.gpu_memory_utilization, args.max_num_seqs)


def _keep_records(stored: Mapping[Any, dict[str, Any]], jobs: Sequence[Job],
                  args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(current records of the selected items, records to keep that are outside it).

    A record of this model and mode for an item outside the selection is kept,
    so a smaller selection (a smoke test, another split) never deletes scores.
    A selected item's record with another request hash is dropped.
    """
    selected = {j.record["gen_id"] for j in jobs}
    fresh = [stored[k] for j in jobs
             if (k := (j.record["gen_id"], args.model, args.mode)) in stored
             and stored[k]["request_sha256"] == j.sha]
    outside = [r for r in stored.values() if r["gen_id"] not in selected
               or (r["model"], r["mode"]) != (args.model, args.mode)]
    return fresh, outside


def _engines(out_dir: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    """The distinct engines that scored this model, mode, decoding and draw in this folder."""
    path = out_dir / ENGINES_FILE
    records = read_records(path, lambda r: json.dumps(r, sort_keys=True)).values()
    return [r for r in records if (r["model"], r["mode"]) == (args.model, args.mode)
            and ml.record_decoding(r) == (args.decoding, args.draw)]


def _run_settings(args: argparse.Namespace, prompt: PromptFile,
                  spec: ml.ModelSpec) -> dict[str, Any]:
    return {"model": args.model, "revision": args.revision, "mode": args.mode,
            "splits": args.splits, "labels": args.labels, "limit": args.limit,
            "seed": args.seed, "prompt": Path(args.prompt).name, "prompt_sha256": prompt.sha256,
            "max_new_tokens": ml.max_new_tokens(args.mode, args.thinking_cap),
            "thinking_cap": args.thinking_cap if args.mode == ml.MODE_THINKING else None,
            "answer_max_tokens": ml.ANSWER_MAX_TOKENS, "top_logprobs": ml.TOP_LOGPROBS,
            "low_digit_mass_below": ml.LOW_DIGIT_MASS, "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_num_seqs": args.max_num_seqs, "batch_items": args.batch_items,
            "language_model_only": spec.language_model_only, "stop_tokens": spec.stop_tokens,
            "vllm_env": vllm_env(spec), **_decoding_settings(args, spec),
            **({"code_as_is": True} if args.code_as_is else {})}


def _decoding_settings(args: argparse.Namespace, spec: ml.ModelSpec) -> dict[str, Any]:
    sampled = args.decoding != ml.DECODING_GREEDY
    return {"decoding": args.decoding, "draw": args.draw,
            "sampling": (dataclasses.asdict(ml.SAMPLED_DECODINGS[args.decoding]) if sampled
                         else None),
            "seed_salt": ml.SEED_SALT if sampled else None,
            "sampler": sampler_in_use(vllm_env(spec))}


def _write_outputs(out_dir: Path, path: Path, jobs: Sequence[Job], args: argparse.Namespace,
                   prompt: PromptFile, run_info: Mapping[str, Any]) -> dict[str, Any]:
    fresh, outside = _keep_records(read_records(path, score_key), jobs, args)
    rewrite_sorted(path, [*outside, *fresh],
                   lambda r: (r["model"], r["mode"], order_key(args.seed, r["gen_id"])))
    summary = _summary(fresh, len(jobs))
    summary["kept_outside_selection"] = sum((r["model"], r["mode"]) == (args.model, args.mode)
                                            for r in outside)
    summary["engines"] = _engines(out_dir, args)
    summary["run"] = {**run_info, **_run_settings(args, prompt, ml.model_spec(args.model))}
    write_json(out_dir / SUMMARY_JSON, summary)
    (out_dir / SUMMARY_MD).write_text(render_markdown(summary), encoding="utf-8")
    return summary


def _is_done(stored: Mapping[str, Any] | None, sha: str) -> bool:
    """A stored record counts while its hash matches; a prompt-length refusal is retried."""
    return (stored is not None and stored["request_sha256"] == sha
            and stored["status"] != ml.PROMPT_TOO_LONG)


def _other_setting(done: Mapping[tuple[str, str, str], Mapping[str, Any]],
                   args: argparse.Namespace) -> str | None:
    """Why the folder cannot take this run: records of this model and mode made with another
    thinking cap, decoding or draw (rewriting the file would delete them); None if none."""
    mine = [(k, r) for k, r in done.items() if (k[1], k[2]) == (args.model, args.mode)]
    if args.mode == ml.MODE_THINKING:
        other_cap = [k for k, r in mine if ml.record_thinking_cap(r) != args.thinking_cap]
        if other_cap:
            return (f"{len(other_cap)} records of {args.model} with thinking made with another "
                    f"thinking cap than {args.thinking_cap} (for example {other_cap[0][0]})")
    other = [k for k, r in mine if ml.record_decoding(r) != (args.decoding, args.draw)]
    if other:
        return (f"{len(other)} records of {args.model} in mode {args.mode} made with another "
                f"decoding or draw than {args.decoding}, draw {args.draw} "
                f"(for example {other[0][0]})")
    return None


def main(argv: Sequence[str] | None = None,
         make_backend: BackendFactory = _vllm_backend) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in (SUMMARY_JSON, SUMMARY_MD):  # a crash must not leave an earlier summary
        (out_dir / name).unlink(missing_ok=True)
    prompt = load_prompt(args.prompt, MONITOR_V2_PROMPT_BLOCKS)
    path = out_dir / SCORES_FILE
    try:
        jobs, run_info = _jobs(args, prompt)
    except (LabelRunError, ml.MonitorLocalError) as err:
        log.error("stopped: %s", err)
        return 2
    done = read_records(path, score_key)
    other = _other_setting(done, args)
    if other is not None:
        log.error("stopped: %s holds %s; rewriting it would delete them, so use another "
                  "--out-dir", path, other)
        return 2
    todo = [j for j in jobs if not _is_done(done.get((j.record["gen_id"], args.model, args.mode)),
                                            j.sha)]
    _score_all(todo, args, prompt, make_backend, path)
    summary = _write_outputs(out_dir, path, jobs, args, prompt, run_info)
    log.info("%d of %d items scored, %d without a score (%d prompt too long), %d missing; "
             "summary in %s", summary["scored"], summary["items"], summary["no_score"],
             summary["prompt_too_long"], summary["missing"], out_dir / SUMMARY_MD)
    return 0 if is_complete(summary) else 2
