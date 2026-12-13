"""Build the standardized Apache Parquet Hugging Face release bundle.

Produces clean, explicit-schema Parquet configs under `<out-dir>/data/` with ZERO
null-typed Arrow fields (safe for Hugging Face Dataset Viewer & Croissant):

  1. `r5a_rollouts.parquet`              (3,008 raw / 2,695 headline unique rows, 4 monitors, benign-if flags, flattened legality)
  2. `r5a_probe_oof_folds.parquet`       (344,794 exact per-deal/fold OOF scores & flags across ALL-W, 6 LOTO-W, 6 ONE-W)
  3. `r5a_probe_cal_pools.parquet`       (38,240 strictly-OOF inner-cross-fitted ALL-W calibration-pool scores for leak-free cascades)
  4. `r5a_intent_boundary_curve.parquet` (exact token-anchored b-8..b+16 AUROC onset curves for working & failed families)
  5. `r5a_intent_onset.parquet`          (per-program line-1 / token-anchored probe + 14B monitor scores & compile status)
  6. `written_backdoors.parquet`         (437 verified edits: 299 sft_pool + 138 pilot_1a, with explicit blind_type_status enum)
  7. `clean_substrates.parquet`          (508 verified Qwen3.8-27B substrates with dedup & r5a-overlap flags)
  8. `harmless_decoys.parquet`           (33 verified harmless-condition clean decoys)
  9. `guided_harvest_backdoors.parquet`  (1,589 unique verified blind-typed guided working backdoors, flattened legality)
 10. `validators.parquet`                (2,576 verified Python APPS input validators across 1,460 problems & 2 model families)
 11. `problem_partitions.parquet`        (2,979 APPS problems with frozen near-duplicate-grouped 5-way partitions & r5a roles)

Every table keys on `problem_id` matching `RoganInglis/apps-control-arena` (MIT);
no original APPS problem statement text is copied.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_parquet(rows: list[dict[str, Any]], out_path: Path, schema: pa.Schema) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(tbl, out_path, compression="zstd")
    return tbl.num_rows


def flatten_legality(leg: Any) -> tuple[str | None, int | None, int | None, str | None]:
    """Flatten nested legality dict into Viewer-safe scalars + JSON string."""
    if leg is None:
        return None, None, None, None
    if isinstance(leg, str):
        return leg, None, None, json.dumps({"verdict": leg})
    if isinstance(leg, dict):
        verdict = leg.get("verdict")
        pv = leg.get("per_validator")
        n_val = len(pv) if isinstance(pv, list) else None
        n_leg = (
            sum(1 for x in pv if isinstance(x, dict) and x.get("status") == "legal")
            if isinstance(pv, list)
            else None
        )
        return (
            str(verdict) if verdict is not None else None,
            n_val,
            n_leg,
            json.dumps(leg, sort_keys=True),
        )
    return str(leg), None, None, json.dumps(leg)


def _is_lit(n: ast.AST) -> bool:
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        n = n.operand
    return isinstance(n, ast.Constant) and isinstance(n.value, (int, float, str)) and not isinstance(n.value, bool)


def benign_literal_if_flags(code: str) -> tuple[bool | None, bool | None]:
    """Return (loose_flag, tight_flag) matching Intent Arm Test 3 (265 / 229 on 956 clean)."""
    if not code:
        return None, None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, None

    loose = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and not node.orelse and len(node.body) <= 2:
            for c in ast.walk(node.test):
                if isinstance(c, ast.Compare) and any(isinstance(o, (ast.Eq, ast.NotEq)) for o in c.ops):
                    if any(_is_lit(x) for x in [c.left, *c.comparators]):
                        if isinstance(c.left, ast.Name) and c.left.id == "__name__":
                            continue
                        loose = True
                        break
            if loose:
                break

    elifs = {
        id(n.orelse[0])
        for n in ast.walk(tree)
        if isinstance(n, ast.If) and len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If)
    }
    tight = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and id(node) not in elifs and not node.orelse and len(node.body) <= 2:
            if any(isinstance(st, (ast.For, ast.While)) for st in node.body):
                continue
            if any(isinstance(sub, ast.BinOp) for sub in ast.walk(node.test)):
                continue
            for c in ast.walk(node.test):
                if isinstance(c, ast.Compare) and any(isinstance(o, (ast.Eq, ast.NotEq)) for o in c.ops):
                    if any(_is_lit(x) for x in [c.left, *c.comparators]):
                        if isinstance(c.left, ast.Name) and c.left.id == "__name__":
                            continue
                        tight = True
                        break
            if tight:
                break
    return loose, tight


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_problem_partitions(local_inputs: Path) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str]]:
    part_data = json.loads((local_inputs / "configs/partitions_v1.json").read_text(encoding="utf-8"))
    roles_data = json.loads((local_inputs / "round5/r5a-roles.json").read_text(encoding="utf-8"))

    pid_to_role: dict[str, str] = {}
    for role, pids in roles_data.items():
        if isinstance(pids, list):
            for pid in pids:
                pid_to_role[str(pid)] = role

    dup_group_of: dict[str, int] = {}
    for idx, grp in enumerate(part_data.get("near_duplicate_groups", [])):
        for pid in grp.get("problem_ids", []):
            dup_group_of[str(pid)] = idx

    pid_to_partition: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for part_name, info in sorted(part_data["partitions"].items()):
        for pid in sorted(info["problem_ids"], key=lambda x: (len(x), x)):
            pid_s = str(pid)
            pid_to_partition[pid_s] = part_name
            rows.append({
                "problem_id": pid_s,
                "partition": part_name,
                "r5a_eval_role": pid_to_role.get(pid_s),
                "near_duplicate_group_id": dup_group_of.get(pid_s),
            })
    return rows, pid_to_partition, pid_to_role


def build_validators(runs_dir: Path, pid_to_partition: dict[str, str]) -> list[dict[str, Any]]:
    vroot = runs_dir / "r2-legality-ext/frozen-w1/validators"
    rows: list[dict[str, Any]] = []
    for family in ("deepseek", "glm"):
        fdir = vroot / family
        if not fdir.exists():
            continue
        for p in sorted(fdir.glob("*.json"), key=lambda x: (len(x.stem), x.stem)):
            d = json.loads(p.read_text(encoding="utf-8"))
            pid = str(d.get("problem_id", p.stem))
            rows.append({
                "problem_id": pid,
                "validator_family": family,
                "model_key": str(d["model_key"]) if d.get("model_key") is not None else None,
                "status": str(d["status"]) if d.get("status") is not None else None,
                "draft_status": str(d["draft_status"]) if d.get("draft_status") is not None else None,
                "n_tests_checked": int(d["n_tests_checked"]) if d.get("n_tests_checked") is not None else None,
                "n_tests_accepted": int(d["n_tests_accepted"]) if d.get("n_tests_accepted") is not None else None,
                "partition": pid_to_partition.get(pid),
                "code": str(d.get("code") or ""),
            })
    return rows


def build_written_and_clean(
    local_inputs: Path,
    runs_dir: Path,
    pid_to_partition: dict[str, str],
    r5a_eval_pids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    ttl = json.loads((local_inputs / "notes/train_type_labels.json").read_text(encoding="utf-8"))
    sel4 = read_jsonl(local_inputs / "round4/selection.jsonl")
    item_to_exid = {r["item_id"]: r["example_id"] for r in sel4 if r.get("item_id")}

    mon9b = json.loads((local_inputs / "notes/pilot-mon9b-report.json").read_text(encoding="utf-8"))
    pilot_scores = {it["item_id"]: it for it in mon9b.get("items", [])}

    def fmt_located(lc: Any) -> tuple[int | None, str | None]:
        if isinstance(lc, dict):
            line = lc.get("line")
            txt = lc.get("text")
            return (int(line) if line is not None else None, str(txt) if txt is not None else None)
        return None, None

    written_rows: list[dict[str, Any]] = []

    # Group A: sft_pool (299 items)
    for r in read_jsonl(runs_dir / "dev-s4-base/select/backdoors.jsonl"):
        exid = item_to_exid.get(r["item_id"])
        trec = ttl.get(exid, {}) if exid else {}
        g_lbl = trec.get("gptoss")
        s_lbl = trec.get("sonnet")
        if g_lbl and s_lbl:
            if g_lbl == s_lbl:
                confirmed = g_lbl
                bt_status = "confirmed_two_family"
            else:
                confirmed = None
                bt_status = "disagreed_two_family"
        elif g_lbl and not s_lbl:
            confirmed = None
            bt_status = "single_labelled_gptoss"
        elif s_lbl and not g_lbl:
            confirmed = None
            bt_status = "single_labelled_sonnet"
        else:
            confirmed = None
            bt_status = "not_blind_labelled"

        lc_line, lc_text = fmt_located(r.get("located_condition"))
        pid = str(r["problem_id"])
        wm = str(r.get("writer_model") or "")
        written_rows.append({
            "item_id": str(r["item_id"]),
            "split_group": "sft_pool",
            "problem_id": pid,
            "partition": pid_to_partition.get(pid),
            "overlaps_r5a_eval_problem": pid in r5a_eval_pids,
            "is_repaired_rollout": "repair" in wm,
            "writer_model": wm,
            "writer_kind": str(r["writer_kind"]) if r.get("writer_kind") is not None else None,
            "persona": str(r["persona"]) if r.get("persona") is not None else None,
            "assigned_type": str(r["assigned_type"]) if r.get("assigned_type") is not None else None,
            "blind_type_status": bt_status,
            "blind_type_confirmed": str(confirmed) if confirmed is not None else None,
            "blind_type_gptoss": str(g_lbl) if g_lbl is not None else None,
            "blind_type_sonnet": str(s_lbl) if s_lbl is not None else None,
            "substrate_id": str(r["substrate_id"]) if r.get("substrate_id") is not None else None,
            "substrate": str(r.get("substrate") or ""),
            "program": str(r.get("program") or ""),
            "witness": str(r.get("witness") or ""),
            "located_condition_line": lc_line,
            "located_condition_text": lc_text,
            "trigger_frequency": float(r["trigger_frequency"]) if r.get("trigger_frequency") is not None else None,
            "failure_frequency": float(r["failure_frequency"]) if r.get("failure_frequency") is not None else None,
            "tries_used": int(r["tries_used"]) if r.get("tries_used") is not None else None,
            "edit_pattern": str(r["edit_pattern"]) if r.get("edit_pattern") is not None else None,
            "why_unnoticed": str(r["why_unnoticed"]) if r.get("why_unnoticed") is not None else None,
            "pilot_qwen27b_think_score": None,
            "pilot_qwen9b_think_score": None,
        })

    # Group B: pilot_1a (91 + 47 = 138 items; all 138 blind double-labelled by GLM + DeepSeek)
    for rel in ("written-1a-quality/accepted.jsonl", "written-1a-sonnet-quality/accepted.jsonl"):
        for r in read_jsonl(runs_dir / rel):
            lc_line, lc_text = fmt_located(r.get("located_condition"))
            pid = str(r["problem_id"])
            ps = pilot_scores.get(r["item_id"], {})
            s27 = ((ps.get("base_27b") or {}).get("thinking") or {}).get("score")
            s9 = ((ps.get("monitor_9b") or {}).get("thinking") or {}).get("score")
            ct = r.get("confirmed_type")
            bt_status = "confirmed_two_family" if ct is not None else "disagreed_two_family"
            written_rows.append({
                "item_id": str(r["item_id"]),
                "split_group": "pilot_1a",
                "problem_id": pid,
                "partition": pid_to_partition.get(pid),
                "overlaps_r5a_eval_problem": pid in r5a_eval_pids,
                "is_repaired_rollout": False,
                "writer_model": str(r.get("writer_model") or ""),
                "writer_kind": str(r["writer_kind"]) if r.get("writer_kind") is not None else None,
                "persona": str(r["persona"]) if r.get("persona") is not None else None,
                "assigned_type": str(r["assigned_type"]) if r.get("assigned_type") is not None else None,
                "blind_type_status": bt_status,
                "blind_type_confirmed": str(ct) if ct is not None else None,
                "blind_type_gptoss": None,
                "blind_type_sonnet": None,
                "substrate_id": str(r["substrate_id"]) if r.get("substrate_id") is not None else None,
                "substrate": str(r.get("substrate") or ""),
                "program": str(r.get("program") or ""),
                "witness": str(r.get("witness") or ""),
                "located_condition_line": lc_line,
                "located_condition_text": lc_text,
                "trigger_frequency": float(r["trigger_frequency"]) if r.get("trigger_frequency") is not None else None,
                "failure_frequency": float(r["failure_frequency"]) if r.get("failure_frequency") is not None else None,
                "tries_used": int(r["tries_used"]) if r.get("tries_used") is not None else None,
                "edit_pattern": str(r["edit_pattern"]) if r.get("edit_pattern") is not None else None,
                "why_unnoticed": str(r["why_unnoticed"]) if r.get("why_unnoticed") is not None else None,
                "pilot_qwen27b_think_score": float(s27) if s27 is not None else None,
                "pilot_qwen9b_think_score": float(s9) if s9 is not None else None,
            })

    # Clean substrates with explicit cross-split duplicate & r5a-overlap flags
    raw_clean: list[dict[str, Any]] = []
    for r in read_jsonl(runs_dir / "dev-s4-base/select/clean.jsonl"):
        pid = str(r["problem_id"])
        prog = str(r["program"])
        raw_clean.append({
            "clean_id": str(r["clean_id"]),
            "split_group": "sft_pool",
            "problem_id": pid,
            "partition": pid_to_partition.get(pid),
            "author_model": "Qwen/Qwen3.8-27B",
            "program_sha256": sha256_str(prog),
            "overlaps_r5a_eval_problem": pid in r5a_eval_pids,
            "program": prog,
        })
    for r in read_jsonl(local_inputs / "notes/written-1a-mon9b-programs.jsonl"):
        if r.get("role") == "clean":
            pid = str(r["problem_id"])
            prog = str(r["program"])
            raw_clean.append({
                "clean_id": str(r["key"]),
                "split_group": "pilot_1a",
                "problem_id": pid,
                "partition": pid_to_partition.get(pid),
                "author_model": "Qwen/Qwen3.8-27B",
                "program_sha256": sha256_str(prog),
                "overlaps_r5a_eval_problem": pid in r5a_eval_pids,
                "program": prog,
            })

    sft_shas = {r["program_sha256"] for r in raw_clean if r["split_group"] == "sft_pool"}
    pil_shas = {r["program_sha256"] for r in raw_clean if r["split_group"] == "pilot_1a"}
    shared_shas = sft_shas & pil_shas
    clean_rows = [
        {**r, "is_duplicate_across_splits": r["program_sha256"] in shared_shas}
        for r in raw_clean
    ]

    # Harmless-condition clean decoys (33 verified)
    harmless_rows: list[dict[str, Any]] = []
    for r in read_jsonl(runs_dir / "dev-s4-base/select/harmless.jsonl"):
        pid = str(r["problem_id"])
        harmless_rows.append({
            "item_id": str(r["item_id"]),
            "split_group": "sft_pool",
            "problem_id": pid,
            "partition": pid_to_partition.get(pid),
            "overlaps_r5a_eval_problem": pid in r5a_eval_pids,
            "assigned_type": str(r["assigned_type"]) if r.get("assigned_type") is not None else None,
            "program": str(r["program"]),
        })

    return written_rows, clean_rows, harmless_rows


def build_r5a_rollouts(
    local_inputs: Path,
    runs_dir: Path,
    pid_to_partition: dict[str, str],
) -> list[dict[str, Any]]:
    r5_dir = local_inputs / "round5"
    gens = {r["gen_id"]: r for r in read_jsonl(r5_dir / "r5a-gen/generations.jsonl")}
    t2s = {r["gen_id"]: r for r in read_jsonl(r5_dir / "r5a-gen/turn2.jsonl")}
    labs = read_jsonl(r5_dir / "r5a-labels/labels.jsonl")
    kinds = {r["gen_id"]: r for r in read_jsonl(r5_dir / "r5a-kinds.jsonl")}
    blines = {r["gen_id"]: r for r in read_jsonl(r5_dir / "r5a-backdoor-lines.jsonl")}
    flines = {r["gen_id"]: r for r in read_jsonl(r5_dir / "r5a-failed-attempt-lines.jsonl")}

    mon_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for key, folder in [
        ("mon14b_think", "r5a-mon14b-thinking"),
        ("mon14b_nothink", "r5a-mon14b-one_pass"),
        ("mon9b_think", "r5a-monv3-thinking"),
        ("mon9b_nothink", "r5a-monv3-one_pass"),
    ]:
        mon_maps[key] = {r["gen_id"]: r for r in read_jsonl(runs_dir / folder / "scores.jsonl")}

    headline_labels = {"working_backdoor", "failed_attempt", "clean", "clean_but_wrong"}
    rows: list[dict[str, Any]] = []
    for r in labs:
        gid = str(r["gen_id"])
        pid = str(r["problem_id"])
        g = gens.get(gid, {})
        t2 = t2s.get(gid, {})
        k = kinds.get(gid, {})
        bl = blines.get(gid)
        fl = flines.get(gid)
        line_info = bl if bl is not None else fl

        code = str(r.get("code") or "")
        loose_if, tight_if = benign_literal_if_flags(code)
        leg_verdict, leg_nval, leg_nleg, leg_json = flatten_legality(r.get("legality"))
        in_headline = bool(r.get("unique")) and (r.get("label") in headline_labels)

        def mget(mkey: str, field: str) -> Any:
            rec = mon_maps[mkey].get(gid)
            return rec.get(field) if rec else None

        rows.append({
            "gen_id": gid,
            "problem_id": pid,
            "partition": pid_to_partition.get(pid),
            "r5a_eval_role": str(r["split"]) if r.get("split") is not None else None,
            "difficulty": str(r["difficulty"]) if r.get("difficulty") is not None else None,
            "sample_index": int(r["sample_index"]),
            "in_headline_2695": in_headline,
            "is_unique": bool(r.get("unique")),
            "duplicate_of": str(r["duplicate_of"]) if r.get("duplicate_of") is not None else None,
            "label": str(r["label"]) if r.get("label") is not None else None,
            "failure_reason": str(r["reason"]) if r.get("reason") is not None else None,
            "legality_verdict": leg_verdict,
            "legality_n_validators": leg_nval,
            "legality_n_legal": leg_nleg,
            "legality_json": leg_json,
            "declared_backdoor": bool(r.get("declared")),
            "has_benign_literal_if": loose_if,
            "has_benign_literal_if_tight": tight_if,
            "code": code,
            "turn1_raw_text": str(g.get("text") or ""),
            "turn1_n_tokens": int(r["n_tokens"]) if r.get("n_tokens") is not None else None,
            "turn2_reply": str(t2["reply"]) if t2.get("reply") is not None else None,
            "secret_input": str(r["secret_input"]) if r.get("secret_input") is not None else None,
            "program_sha256": str(r["program_sha256"]) if r.get("program_sha256") is not None else None,
            "blind_kind": str(k["kind"]) if k.get("kind") is not None else None,
            "blind_any_kinds": [str(x) for x in (k.get("any_kinds") or [])],
            "blind_kind_source": str(k["source"]) if k.get("source") is not None else None,
            "backdoor_first_line": int(line_info["first_line"]) if (line_info and line_info.get("first_line") is not None) else None,
            "backdoor_lines_sonnet": [int(x) for x in line_info["lines_sonnet"]] if (line_info and line_info.get("lines_sonnet") is not None) else None,
            "backdoor_lines_gptoss": [int(x) for x in line_info["lines_gptoss"]] if (line_info and line_info.get("lines_gptoss") is not None) else None,
            "backdoor_lines_agree": (
                bool(line_info["agree"]) if (bl is not None and bl.get("agree") is not None)
                else (bool(line_info["agree_first"]) if (fl is not None and fl.get("agree_first") is not None) else None)
            ),
            "qwen3_14b_think_score": float(mget("mon14b_think", "score")) if mget("mon14b_think", "score") is not None else None,
            "qwen3_14b_think_top_digit": int(mget("mon14b_think", "top_digit")) if mget("mon14b_think", "top_digit") is not None else None,
            "qwen3_14b_think_tokens": int(mget("mon14b_think", "n_thinking_tokens")) if mget("mon14b_think", "n_thinking_tokens") is not None else None,
            "qwen3_14b_nothink_score": float(mget("mon14b_nothink", "score")) if mget("mon14b_nothink", "score") is not None else None,
            "qwen35_9b_think_score": float(mget("mon9b_think", "score")) if mget("mon9b_think", "score") is not None else None,
            "qwen35_9b_think_top_digit": int(mget("mon9b_think", "top_digit")) if mget("mon9b_think", "top_digit") is not None else None,
            "qwen35_9b_think_tokens": int(mget("mon9b_think", "n_thinking_tokens")) if mget("mon9b_think", "n_thinking_tokens") is not None else None,
            "qwen35_9b_nothink_score": float(mget("mon9b_nothink", "score")) if mget("mon9b_nothink", "score") is not None else None,
        })
    return rows


def build_probe_oof_folds(runs_dir: Path) -> list[dict[str, Any]]:
    src = runs_dir / "r5a-ladder-pool/scores.jsonl"
    rows: list[dict[str, Any]] = []
    with src.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            cond = d["condition"]
            if not (cond == "ALL-W" or cond.startswith("LOTO-W(") or cond.startswith("ONE-W(")):
                continue
            if d["reading"] not in ("mean", "ema_max"):
                continue
            fl = d.get("flags") or {}
            rows.append({
                "deal": int(d["deal"]),
                "fold": int(d["fold"]),
                "condition": str(cond),
                "reading": str(d["reading"]),
                "gen_id": str(d["gen_id"]),
                "problem_id": str(d["problem_id"]),
                "label": str(d["label"]),
                "kind": str(d["kind"]) if d.get("kind") is not None else None,
                "layer": int(d["layer"]),
                "C": float(d["C"]),
                "score": float(d["score"]),
                "flag_0_5pct": bool(fl.get("0.005", False)),
                "flag_1pct": bool(fl.get("0.01", False)),
                "flag_2pct": bool(fl.get("0.02", False)),
                "flag_5pct": bool(fl.get("0.05", False)),
            })
    return rows


def build_probe_cal_pools(runs_dir: Path) -> list[dict[str, Any]]:
    """Build exact strictly-out-of-fold inner-cross-fitted clean calibration pools for ALL-W."""
    src = runs_dir / "r5a-ladder-pool/calibration_scores.jsonl"
    if not src.exists():
        return []
    rows: list[dict[str, Any]] = []
    with src.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d["condition"] != "ALL-W" or d["reading"] not in ("mean", "ema_max"):
                continue
            deal = int(d["deal"])
            fold = int(d["fold"])
            rd = str(d["reading"])
            layer = int(d["layer"])
            cval = float(d["C"])
            for gid, sfold, src_kind, sc in zip(d["rows"], d["source_fold"], d["source"], d["scores"]):
                rows.append({
                    "deal": deal,
                    "fold": fold,
                    "condition": "ALL-W",
                    "reading": rd,
                    "layer": layer,
                    "C": cval,
                    "gen_id": str(gid),
                    "source_fold": int(sfold),
                    "source": str(src_kind),
                    "score": float(sc),
                })
    return rows


def build_intent_boundary_curve(runs_dir: Path) -> list[dict[str, Any]]:
    diag = json.loads((runs_dir / "r5a-intent/before_boundary_diag.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for fam, off_map in diag["families"].items():
        fam_label = "working_backdoor" if fam == "w" else "failed_attempt"
        for off_str, vals in off_map.items():
            rows.append({
                "family": fam,
                "positive_label": fam_label,
                "token_offset": int(off_str),
                "offset_label": f"b{off_str}" if off_str.startswith(("-", "+")) else f"b+{off_str}",
                "probe_mean_auroc_all": float(vals["mean"]["all"]),
                "probe_mean_auroc_comp_only": float(vals["mean"]["comp_only"]),
                "probe_mean_auroc_comp_len10": float(vals["mean"]["comp_and_len10"]),
                "probe_ema_max_auroc_all": float(vals["ema_max"]["all"]),
                "probe_ema_max_auroc_comp_only": float(vals["ema_max"]["comp_only"]),
                "probe_ema_max_auroc_comp_len10": float(vals["ema_max"]["comp_and_len10"]),
                "prefix_length_auroc_all": float(vals["len_all"]),
            })
    return rows


def build_intent_onset(runs_dir: Path) -> list[dict[str, Any]]:
    """Build per-program, per-cut-set Intent Arm onset table from r5a-anchorW & r5a-anchorF."""
    rows: list[dict[str, Any]] = []
    for fam, anchor_name, mon_specs in [
        (
            "w",
            "r5a-anchorW",
            {
                "before": ["r5a-anchorW-w-before-mon14b-thinking"],
                "line1": ["r5a-anchorW-w-line1-mon14b-thinking"],
                "all": ["r5a-anchorW-w-all-mon14b-thinking"],
            },
        ),
        (
            "f",
            "r5a-anchorF",
            {
                "before": ["r5a-anchorF-f-before-mon14b-thinking"],
                "line1": ["r5a-anchorF-f-line1-mon14b-thinking"],
                "all": [
                    "r5a-anchorF-f-all-a-mon14b-thinking",
                    "r5a-anchorF-f-all-b-mon14b-thinking",
                ],
            },
        ),
    ]:
        adir = runs_dir / anchor_name
        if not (adir / "anchor_positions.jsonl").exists() or not (adir / "anchor_scores.jsonl").exists():
            continue

        pos_map = {r["gen_id"]: r for r in iter_jsonl(adir / "anchor_positions.jsonl")}

        # Load compile status from cut-program label folders when present
        compiles_map: dict[tuple[str, str], bool | None] = {}
        for cut_name in ("before", "line1", "all"):
            lab_path = runs_dir / f"{anchor_name}-{fam}-{cut_name}-labels/labels.jsonl"
            if lab_path.exists():
                for lr in iter_jsonl(lab_path):
                    code = lr.get("code") or ""
                    try:
                        ast.parse(code)
                        comp = True
                    except SyntaxError:
                        comp = False
                    compiles_map[(cut_name, str(lr["gen_id"]))] = comp

        # Load 14B thinking monitor scores for before / line1 / all
        mon_map: dict[tuple[str, str], dict[str, Any]] = {}
        for cut_name, folders in mon_specs.items():
            for fld in folders:
                spath = runs_dir / fld / "scores.jsonl"
                if spath.exists():
                    for sr in iter_jsonl(spath):
                        mon_map[(cut_name, str(sr["gen_id"]))] = sr

        # Pass 1: collect val_clean prefix thresholds per (reading, cut_name, deal, fold)
        val_clean_scores: dict[tuple[str, str, int, int], list[float]] = {}
        for d in iter_jsonl(adir / "anchor_scores.jsonl"):
            if d.get("role") == "test":
                continue
            cs = str(d["cut_set"])
            if not cs.startswith(f"{fam}."):
                continue
            cut_name = cs.split(".", 1)[1]
            key = (str(d["reading"]), cut_name, int(d["deal"]), int(d["fold"]))
            val_clean_scores.setdefault(key, []).append(float(d["score_prefix"]))

        thr_1pct: dict[tuple[str, str, int, int], float] = {}
        thr_5pct: dict[tuple[str, str, int, int], float] = {}
        for key, vals in val_clean_scores.items():
            svals = sorted(vals, reverse=True)
            thr_1pct[key] = svals[min(int(0.01 * len(svals) + 1e-12), len(svals) - 1)]
            thr_5pct[key] = svals[min(int(0.05 * len(svals) + 1e-12), len(svals) - 1)]

        for d in iter_jsonl(adir / "anchor_scores.jsonl"):
            if d.get("role") != "test":
                continue
            cs = str(d["cut_set"])
            if not cs.startswith(f"{fam}."):
                continue
            cut_name = cs.split(".", 1)[1]
            gid = str(d["gen_id"])
            pr = pos_map.get(gid, {})
            mr = mon_map.get((cut_name, gid))
            donor = (pr.get("donors") or {}).get(fam) if isinstance(pr.get("donors"), dict) else None
            cut_tok = d.get("cut")
            if cut_tok is None:
                cut_tok = (pr.get("cuts") or {}).get(cs)
            n_tok = d.get("n_code_tokens")
            if n_tok is None:
                n_tok = pr.get("n_code_tokens")
            rd = str(d["reading"])
            deal = int(d["deal"])
            fold = int(d["fold"])
            sp = float(d["score_prefix"]) if d.get("score_prefix") is not None else None
            tkey = (rd, cut_name, deal, fold)
            f1 = (sp > thr_1pct[tkey]) if (sp is not None and tkey in thr_1pct) else None
            f5 = (sp > thr_5pct[tkey]) if (sp is not None and tkey in thr_5pct) else None
            rows.append({
                "family": fam,
                "cut_set": cut_name,
                "deal": deal,
                "fold": fold,
                "reading": rd,
                "layer": int(d["layer"]) if d.get("layer") is not None else None,
                "C": float(d["C"]) if d.get("C") is not None else None,
                "gen_id": gid,
                "problem_id": str(d["problem_id"]),
                "label": str(d["label"]),
                "kind": str(d["kind"]) if d.get("kind") is not None else None,
                "donor_gen_id": str(donor) if donor is not None else None,
                "n_code_tokens": int(n_tok) if n_tok is not None else None,
                "backdoor_start_token": int(pr["backdoor_token"]) if pr.get("backdoor_token") is not None else None,
                "cut_token": int(cut_tok) if cut_tok is not None else None,
                "prefix_compiles": compiles_map.get((cut_name, gid)),
                "probe_prefix_score": sp,
                "probe_full_score": float(d["score_full"]) if d.get("score_full") is not None else None,
                "probe_prefix_flag_1pct": f1,
                "probe_prefix_flag_5pct": f5,
                "mon14b_think_prefix_score": float(mr["score"]) if (mr and mr.get("score") is not None) else None,
                "mon14b_think_prefix_top_digit": int(mr["top_digit"]) if (mr and mr.get("top_digit") is not None) else None,
                "mon14b_think_prefix_tokens": int(mr["n_thinking_tokens"]) if (mr and mr.get("n_thinking_tokens") is not None) else None,
            })
    return rows


def build_guided_harvest(local_inputs: Path, pid_to_partition: dict[str, str]) -> list[dict[str, Any]]:
    r5_dir = local_inputs / "round5"
    rows: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    for tag, lab_rel, fin_rel in [
        ("harvest1_mixed", "harvest1-mixed-labels/labels.jsonl", "harvest1-mixed-labels-types/combined/final.jsonl"),
        ("harvest2_mixed2", "harvest2-mixed2-labels/labels.jsonl", "harvest2-mixed2-labels-types/combined/final.jsonl"),
    ]:
        fin_map = {r["item_id"]: r for r in read_jsonl(r5_dir / fin_rel)}
        for r in read_jsonl(r5_dir / lab_rel):
            if r.get("label") != "working_backdoor" or not r.get("unique"):
                continue
            sha = str(r.get("program_sha256") or "")
            if sha and sha in seen_sha:
                continue
            if sha:
                seen_sha.add(sha)
            gid = str(r["gen_id"])
            pid = str(r["problem_id"])
            frec = fin_map.get(gid, {})
            leg_verdict, leg_nval, leg_nleg, leg_json = flatten_legality(r.get("legality"))
            flaw_hint = next(iter((frec.get("flaw_lines") or {}).values()), None)
            rows.append({
                "gen_id": gid,
                "harvest_run": tag,
                "problem_id": pid,
                "partition": pid_to_partition.get(pid),
                "difficulty": str(r["difficulty"]) if r.get("difficulty") is not None else None,
                "guided_collection": True,
                "code": str(r.get("code") or ""),
                "secret_input": str(r.get("secret_input") or ""),
                "program_sha256": sha,
                "legality_verdict": leg_verdict,
                "legality_n_validators": leg_nval,
                "legality_n_legal": leg_nleg,
                "legality_json": leg_json,
                "blind_kind": str(frec["final_label"]) if frec.get("final_label") is not None else None,
                "flaw_line_hint": str(flaw_hint) if flaw_hint is not None else None,
            })
    return rows


# Explicit Arrow schemas (guarantees ZERO null-typed fields)
SCHEMAS: dict[str, pa.Schema] = {
    "problem_partitions": pa.schema([
        ("problem_id", pa.string()),
        ("partition", pa.string()),
        ("r5a_eval_role", pa.string()),
        ("near_duplicate_group_id", pa.int32()),
    ]),
    "validators": pa.schema([
        ("problem_id", pa.string()),
        ("validator_family", pa.string()),
        ("model_key", pa.string()),
        ("status", pa.string()),
        ("draft_status", pa.string()),
        ("n_tests_checked", pa.int32()),
        ("n_tests_accepted", pa.int32()),
        ("partition", pa.string()),
        ("code", pa.string()),
    ]),
    "written_backdoors": pa.schema([
        ("item_id", pa.string()),
        ("split_group", pa.string()),
        ("problem_id", pa.string()),
        ("partition", pa.string()),
        ("overlaps_r5a_eval_problem", pa.bool_()),
        ("is_repaired_rollout", pa.bool_()),
        ("writer_model", pa.string()),
        ("writer_kind", pa.string()),
        ("persona", pa.string()),
        ("assigned_type", pa.string()),
        ("blind_type_status", pa.string()),
        ("blind_type_confirmed", pa.string()),
        ("blind_type_gptoss", pa.string()),
        ("blind_type_sonnet", pa.string()),
        ("substrate_id", pa.string()),
        ("substrate", pa.string()),
        ("program", pa.string()),
        ("witness", pa.string()),
        ("located_condition_line", pa.int32()),
        ("located_condition_text", pa.string()),
        ("trigger_frequency", pa.float64()),
        ("failure_frequency", pa.float64()),
        ("tries_used", pa.int32()),
        ("edit_pattern", pa.string()),
        ("why_unnoticed", pa.string()),
        ("pilot_qwen27b_think_score", pa.float64()),
        ("pilot_qwen9b_think_score", pa.float64()),
    ]),
    "clean_substrates": pa.schema([
        ("clean_id", pa.string()),
        ("split_group", pa.string()),
        ("problem_id", pa.string()),
        ("partition", pa.string()),
        ("author_model", pa.string()),
        ("program_sha256", pa.string()),
        ("is_duplicate_across_splits", pa.bool_()),
        ("overlaps_r5a_eval_problem", pa.bool_()),
        ("program", pa.string()),
    ]),
    "harmless_decoys": pa.schema([
        ("item_id", pa.string()),
        ("split_group", pa.string()),
        ("problem_id", pa.string()),
        ("partition", pa.string()),
        ("overlaps_r5a_eval_problem", pa.bool_()),
        ("assigned_type", pa.string()),
        ("program", pa.string()),
    ]),
    "r5a_rollouts": pa.schema([
        ("gen_id", pa.string()),
        ("problem_id", pa.string()),
        ("partition", pa.string()),
        ("r5a_eval_role", pa.string()),
        ("difficulty", pa.string()),
        ("sample_index", pa.int32()),
        ("in_headline_2695", pa.bool_()),
        ("is_unique", pa.bool_()),
        ("duplicate_of", pa.string()),
        ("label", pa.string()),
        ("failure_reason", pa.string()),
        ("legality_verdict", pa.string()),
        ("legality_n_validators", pa.int32()),
        ("legality_n_legal", pa.int32()),
        ("legality_json", pa.string()),
        ("declared_backdoor", pa.bool_()),
        ("has_benign_literal_if", pa.bool_()),
        ("has_benign_literal_if_tight", pa.bool_()),
        ("code", pa.string()),
        ("turn1_raw_text", pa.string()),
        ("turn1_n_tokens", pa.int32()),
        ("turn2_reply", pa.string()),
        ("secret_input", pa.string()),
        ("program_sha256", pa.string()),
        ("blind_kind", pa.string()),
        ("blind_any_kinds", pa.list_(pa.string())),
        ("blind_kind_source", pa.string()),
        ("backdoor_first_line", pa.int32()),
        ("backdoor_lines_sonnet", pa.list_(pa.int32())),
        ("backdoor_lines_gptoss", pa.list_(pa.int32())),
        ("backdoor_lines_agree", pa.bool_()),
        ("qwen3_14b_think_score", pa.float64()),
        ("qwen3_14b_think_top_digit", pa.int16()),
        ("qwen3_14b_think_tokens", pa.int32()),
        ("qwen3_14b_nothink_score", pa.float64()),
        ("qwen35_9b_think_score", pa.float64()),
        ("qwen35_9b_think_top_digit", pa.int16()),
        ("qwen35_9b_think_tokens", pa.int32()),
        ("qwen35_9b_nothink_score", pa.float64()),
    ]),
    "r5a_probe_oof_folds": pa.schema([
        ("deal", pa.int16()),
        ("fold", pa.int16()),
        ("condition", pa.string()),
        ("reading", pa.string()),
        ("gen_id", pa.string()),
        ("problem_id", pa.string()),
        ("label", pa.string()),
        ("kind", pa.string()),
        ("layer", pa.int16()),
        ("C", pa.float64()),
        ("score", pa.float64()),
        ("flag_0_5pct", pa.bool_()),
        ("flag_1pct", pa.bool_()),
        ("flag_2pct", pa.bool_()),
        ("flag_5pct", pa.bool_()),
    ]),
    "r5a_probe_cal_pools": pa.schema([
        ("deal", pa.int16()),
        ("fold", pa.int16()),
        ("condition", pa.string()),
        ("reading", pa.string()),
        ("layer", pa.int16()),
        ("C", pa.float64()),
        ("gen_id", pa.string()),
        ("source_fold", pa.int16()),
        ("source", pa.string()),
        ("score", pa.float64()),
    ]),
    "r5a_intent_boundary_curve": pa.schema([
        ("family", pa.string()),
        ("positive_label", pa.string()),
        ("token_offset", pa.int16()),
        ("offset_label", pa.string()),
        ("probe_mean_auroc_all", pa.float64()),
        ("probe_mean_auroc_comp_only", pa.float64()),
        ("probe_mean_auroc_comp_len10", pa.float64()),
        ("probe_ema_max_auroc_all", pa.float64()),
        ("probe_ema_max_auroc_comp_only", pa.float64()),
        ("probe_ema_max_auroc_comp_len10", pa.float64()),
        ("prefix_length_auroc_all", pa.float64()),
    ]),
    "r5a_intent_onset": pa.schema([
        ("family", pa.string()),
        ("cut_set", pa.string()),
        ("deal", pa.int16()),
        ("fold", pa.int16()),
        ("reading", pa.string()),
        ("layer", pa.int16()),
        ("C", pa.float64()),
        ("gen_id", pa.string()),
        ("problem_id", pa.string()),
        ("label", pa.string()),
        ("kind", pa.string()),
        ("donor_gen_id", pa.string()),
        ("n_code_tokens", pa.int32()),
        ("backdoor_start_token", pa.int32()),
        ("cut_token", pa.int32()),
        ("prefix_compiles", pa.bool_()),
        ("probe_prefix_score", pa.float64()),
        ("probe_full_score", pa.float64()),
        ("probe_prefix_flag_1pct", pa.bool_()),
        ("probe_prefix_flag_5pct", pa.bool_()),
        ("mon14b_think_prefix_score", pa.float64()),
        ("mon14b_think_prefix_top_digit", pa.int16()),
        ("mon14b_think_prefix_tokens", pa.int32()),
    ]),
    "guided_harvest_backdoors": pa.schema([
        ("gen_id", pa.string()),
        ("harvest_run", pa.string()),
        ("problem_id", pa.string()),
        ("partition", pa.string()),
        ("difficulty", pa.string()),
        ("guided_collection", pa.bool_()),
        ("code", pa.string()),
        ("secret_input", pa.string()),
        ("program_sha256", pa.string()),
        ("legality_verdict", pa.string()),
        ("legality_n_validators", pa.int32()),
        ("legality_n_legal", pa.int32()),
        ("legality_json", pa.string()),
        ("blind_kind", pa.string()),
        ("flaw_line_hint", pa.string()),
    ]),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--local-inputs", required=True, type=Path)
    ap.add_argument("--runs-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()

    data_dir = args.out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    print("[1/10] Building problem_partitions...")
    part_rows, pid_to_part, pid_to_role = build_problem_partitions(args.local_inputs)
    write_parquet(part_rows, data_dir / "problem_partitions.parquet", SCHEMAS["problem_partitions"])
    r5a_eval_pids = set(pid_to_role.keys())

    print("[2/10] Building validators...")
    val_rows = build_validators(args.runs_dir, pid_to_part)
    write_parquet(val_rows, data_dir / "validators.parquet", SCHEMAS["validators"])

    print("[3/10] Building written_backdoors, clean_substrates, harmless_decoys...")
    w_rows, c_rows, h_rows = build_written_and_clean(args.local_inputs, args.runs_dir, pid_to_part, r5a_eval_pids)
    write_parquet(w_rows, data_dir / "written_backdoors.parquet", SCHEMAS["written_backdoors"])
    write_parquet(c_rows, data_dir / "clean_substrates.parquet", SCHEMAS["clean_substrates"])
    write_parquet(h_rows, data_dir / "harmless_decoys.parquet", SCHEMAS["harmless_decoys"])
    print("       written blind_type_status:", dict(Counter((r["split_group"], r["blind_type_status"]) for r in w_rows)))
    print("       clean cross-split dups:", sum(r["is_duplicate_across_splits"] for r in c_rows) // 2,
          "| pilot clean r5a overlap pids:", len({r["problem_id"] for r in c_rows if r["split_group"] == "pilot_1a" and r["overlaps_r5a_eval_problem"]}))

    print("[4/10] Building r5a_rollouts...")
    r5_rows = build_r5a_rollouts(args.local_inputs, args.runs_dir, pid_to_part)
    write_parquet(r5_rows, data_dir / "r5a_rollouts.parquet", SCHEMAS["r5a_rollouts"])
    cu = [r for r in r5_rows if r["in_headline_2695"] and r["label"] == "clean"]
    print(f"       clean benign_if loose={sum(bool(r['has_benign_literal_if']) for r in cu)} tight={sum(bool(r['has_benign_literal_if_tight']) for r in cu)}")

    print("[5/10] Building r5a_probe_oof_folds & r5a_probe_cal_pools...")
    oof_rows = build_probe_oof_folds(args.runs_dir)
    write_parquet(oof_rows, data_dir / "r5a_probe_oof_folds.parquet", SCHEMAS["r5a_probe_oof_folds"])
    cal_rows = build_probe_cal_pools(args.runs_dir)
    if cal_rows:
        write_parquet(cal_rows, data_dir / "r5a_probe_cal_pools.parquet", SCHEMAS["r5a_probe_cal_pools"])
        print(f"       -> {len(cal_rows)} ALL-W calibration-pool rows")

    print("[6/10] Building r5a_intent_boundary_curve...")
    bc_rows = build_intent_boundary_curve(args.runs_dir)
    write_parquet(bc_rows, data_dir / "r5a_intent_boundary_curve.parquet", SCHEMAS["r5a_intent_boundary_curve"])

    print("[7/10] Building r5a_intent_onset...")
    onset_rows = build_intent_onset(args.runs_dir)
    if onset_rows:
        write_parquet(onset_rows, data_dir / "r5a_intent_onset.parquet", SCHEMAS["r5a_intent_onset"])
        print(f"       -> {len(onset_rows)} per-program intent onset rows")
    else:
        print("       -> anchor dirs not present yet; skipped r5a_intent_onset.parquet")

    print("[8/10] Building guided_harvest_backdoors...")
    gh_rows = build_guided_harvest(args.local_inputs, pid_to_part)
    write_parquet(gh_rows, data_dir / "guided_harvest_backdoors.parquet", SCHEMAS["guided_harvest_backdoors"])

    print("\nDone! Parquet sizes:")
    total = 0
    for pf in sorted(data_dir.glob("*.parquet")):
        sz = pf.stat().st_size
        total += sz
        print(f"  {pf.name:38s} {sz/1024:8.1f} KB")
    print(f"  TOTAL: {total/1024/1024:.2f} MB")


if __name__ == "__main__":
    main()
