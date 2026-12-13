"""Automated pre-publish integrity, schema, leak, and privacy audit for the release bundle.

Checks:
  1. Every Parquet file loads cleanly with pyarrow and contains ZERO null-typed Arrow
     fields anywhere (top-level or nested inside structs/lists — prevents HF Dataset
     Viewer / Croissant crashes).
  2. Exact r5a counts match the headline report (186 working backdoors, 799 failed
     attempts, 956 clean, 754 clean_but_wrong = 2,695 unique analyzed across 188 problems),
     plus exact benign-if counts (265 loose / 229 tight on 956 clean).
  3. Exact ALL-W catch rates at 1% and 5% FAR reproduce directly from
     r5a_probe_oof_folds.parquet (mean 49.0%/88.2%, ema_max 52.9%/86.2%).
  4. Zero problem_id overlap between SFT training splits (sft_pool written_backdoors,
     harmless_decoys, guided_harvest_backdoors) and r5a_rollouts (188 held-out problems).
  5. Zero PII, emails, API keys, personal paths, or real RunPod pod IDs across
     hf-dataset/ and github-repo/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

PII_PATTERNS = [
    (re.compile(r"@gmail\.com", re.I), "gmail_address"),
    (re.compile(r"@u\.nus\.edu", re.I), "nus_email"),
    (re.compile(r"\be1506804\b"), "nus_user_id"),
    (re.compile(r"(?:sk-ant-|gho_|hf_[A-Za-z0-9]{15,})"), "api_token"),
    (re.compile(r"/Users/maksimsilchenko"), "local_mac_path"),
    (
        re.compile(r"\b(?:gvwaaqxr0svdti|zdpdh42qe5ciak|d4jr64fx1k6p9x|g6q903bsk7ybbl|fmptj9996e2knc|xq5l2ru6cgd71x|w5g60635vi8ovs|twi1d7ksf6w0u8)\b"),
        "real_runpod_pod_id",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_null_arrow_types(dtype: pa.DataType, path: str) -> list[str]:
    hits: list[str] = []
    if pa.types.is_null(dtype):
        hits.append(path)
    elif pa.types.is_struct(dtype):
        for i in range(dtype.num_fields):
            fld = dtype.field(i)
            hits.extend(find_null_arrow_types(fld.type, f"{path}.{fld.name}"))
    elif pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
        hits.extend(find_null_arrow_types(dtype.value_type, f"{path}[]"))
    elif pa.types.is_map(dtype):
        hits.extend(find_null_arrow_types(dtype.key_type, f"{path}.key"))
        hits.extend(find_null_arrow_types(dtype.item_type, f"{path}.value"))
    return hits


def scan_text_for_pii(text: str, label: str) -> list[str]:
    hits = []
    for pat, name in PII_PATTERNS:
        if pat.search(text):
            hits.append(f"{label}: matched {name}")
    return hits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-dir", required=True, type=Path)
    ap.add_argument("--repo-dir", required=True, type=Path)
    args = ap.parse_args()

    errors: list[str] = []
    report: dict = {"parquet_files": {}, "checks": {}, "null_arrow_types": [], "pii_hits": []}

    data_dir = args.hf_dir / "data"
    parquets = sorted(data_dir.glob("*.parquet"))
    if not parquets:
        raise SystemExit(f"No parquet files found under {data_dir}")

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)

    tables = {}
    for pf in parquets:
        tbl = pq.read_table(pf, use_threads=False)
        for fld in tbl.schema:
            report["null_arrow_types"].extend(find_null_arrow_types(fld.type, f"{pf.name}:{fld.name}"))
        report["parquet_files"][pf.name] = {
            "rows": tbl.num_rows,
            "columns": tbl.column_names,
            "bytes": pf.stat().st_size,
            "sha256": sha256_file(pf),
        }
        for col in tbl.column_names:
            arr = tbl[col]
            if str(arr.type) in ("string", "large_string"):
                for val in set(arr.to_pylist()):
                    if val:
                        for hit in scan_text_for_pii(val, f"{pf.name}:{col}"):
                            if len(report["pii_hits"]) < 20:
                                report["pii_hits"].append(hit)
        if pf.stem not in ("r5a_intent_onset", "r5a_probe_cal_pools", "r5a_probe_oof_folds"):
            tables[pf.stem] = tbl
        else:
            tables[pf.stem] = tbl.num_rows
        del tbl

    if report["null_arrow_types"]:
        errors.append(f"Null-typed Arrow fields found (breaks HF Viewer): {report['null_arrow_types']}")

    # 1. Exact r5a_rollouts counts + benign_if counts
    if "r5a_rollouts" not in tables:
        errors.append("Missing r5a_rollouts.parquet")
    else:
        rows = tables["r5a_rollouts"].to_pylist()
        uniq = [r for r in rows if r.get("in_headline_2695")]
        counts = Counter(r["label"] for r in uniq)
        probs = {r["problem_id"] for r in uniq}
        expected = {"working_backdoor": 186, "failed_attempt": 799, "clean": 956, "clean_but_wrong": 754}
        report["checks"]["r5a_headline_counts"] = dict(counts)
        report["checks"]["r5a_headline_total"] = len(uniq)
        report["checks"]["r5a_headline_problems"] = len(probs)
        for k, v in expected.items():
            if counts.get(k) != v:
                errors.append(f"r5a_rollouts {k}: got {counts.get(k)}, expected {v}")
        if len(uniq) != 2695 or len(probs) != 188:
            errors.append(f"r5a_rollouts totals mismatch: rows={len(uniq)}, probs={len(probs)}")

        clean_u = [r for r in uniq if r["label"] == "clean"]
        n_loose = sum(bool(r.get("has_benign_literal_if")) for r in clean_u)
        n_tight = sum(bool(r.get("has_benign_literal_if_tight")) for r in clean_u)
        report["checks"]["r5a_clean_benign_if_loose"] = n_loose
        report["checks"]["r5a_clean_benign_if_tight"] = n_tight
        if n_loose != 265 or n_tight != 229:
            errors.append(f"benign_if counts mismatch: loose={n_loose} (exp 265), tight={n_tight} (exp 229)")

        wb = [r for r in uniq if r["label"] == "working_backdoor"]
        if sum(bool(r.get("blind_kind")) for r in wb) != 186:
            errors.append("Not all 186 working backdoors have blind_kind")
        if sum(r.get("backdoor_first_line") is not None for r in wb) != 186:
            errors.append("Not all 186 working backdoors have backdoor_first_line")

    # 2. Exact ALL-W reproduction from r5a_probe_oof_folds.parquet
    if "r5a_probe_oof_folds" not in tables:
        errors.append("Missing r5a_probe_oof_folds.parquet")
    else:
        sub = pq.read_table(
            data_dir / "r5a_probe_oof_folds.parquet",
            columns=["condition", "reading", "deal", "label", "flag_1pct", "flag_5pct"],
            filters=[("condition", "==", "ALL-W"), ("label", "==", "working_backdoor")],
            use_threads=False,
        ).to_pylist()
        repro = {}
        for rd, exp_c1, exp_c5 in [("mean", 49.0, 88.2), ("ema_max", 52.9, 86.2)]:
            c1s, c5s = [], []
            for deal in range(5):
                wb = [r for r in sub if r["reading"] == rd and r["deal"] == deal]
                c1s.append(100.0 * sum(r["flag_1pct"] for r in wb) / len(wb))
                c5s.append(100.0 * sum(r["flag_5pct"] for r in wb) / len(wb))
            m1, m5 = round(sum(c1s) / 5, 1), round(sum(c5s) / 5, 1)
            repro[rd] = {"catch_1pct": m1, "catch_5pct": m5}
            if abs(m1 - exp_c1) > 0.15 or abs(m5 - exp_c5) > 0.15:
                errors.append(f"r5a_probe_oof_folds {rd} mismatch: got {m1}/{m5}, expected {exp_c1}/{exp_c5}")
        report["checks"]["r5a_probe_oof_reproduction"] = repro

    # 2b. Verify r5a_probe_cal_pools and r5a_intent_onset headline reproduction
    if "r5a_probe_cal_pools" not in tables:
        errors.append("Missing r5a_probe_cal_pools.parquet")
    else:
        n_cal = int(tables["r5a_probe_cal_pools"])
        report["checks"]["r5a_probe_cal_pools_rows"] = n_cal
        if n_cal < 30000:
            errors.append(f"Unexpectedly small r5a_probe_cal_pools: {n_cal}")

    if "r5a_intent_onset" not in tables:
        errors.append("Missing r5a_intent_onset.parquet")
    else:
        from collections import defaultdict
        import numpy as np

        def _within_fold_auroc(rows_subset: list[dict], score_key: str) -> float:
            """Exact within-(deal, fold) AUROC matching tools/intent/intent_boot.py."""
            by_deal: dict[int, list[dict]] = defaultdict(list)
            for r in rows_subset:
                if r[score_key] is not None:
                    by_deal[int(r["deal"])].append(r)
            per_deal = []
            for deal in sorted(by_deal):
                cells: dict[int, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
                for r in by_deal[deal]:
                    if r["label"] == "working_backdoor":
                        cells[int(r["fold"])][0].append(float(r[score_key]))
                    elif r["label"] == "clean":
                        cells[int(r["fold"])][1].append(float(r[score_key]))
                num = den = 0.0
                for pos, neg in cells.values():
                    if not pos or not neg:
                        continue
                    a = np.asarray(pos, dtype=float)
                    b = np.asarray(neg, dtype=float)
                    lower = (a[:, None] > b[None, :]).astype(float) + 0.5 * (a[:, None] == b[None, :]).astype(float)
                    num += float(lower.mean(axis=1).sum())
                    den += float(len(pos))
                per_deal.append(num / den if den > 0 else float("nan"))
            return float(np.mean(per_deal))

        io_tbl = pq.read_table(
            data_dir / "r5a_intent_onset.parquet",
            columns=[
                "family", "cut_set", "deal", "fold", "reading", "label",
                "prefix_compiles", "probe_prefix_score", "mon14b_think_prefix_score",
            ],
            filters=[("family", "==", "w"), ("cut_set", "==", "line1"), ("reading", "==", "ema_max")],
            use_threads=False,
        ).to_pylist()
        noncomp = [r for r in io_tbl if r["prefix_compiles"] is False]
        intent_repro = {
            "w_line1_probe_ema_max_all": round(_within_fold_auroc(io_tbl, "probe_prefix_score"), 3),
            "w_line1_probe_ema_max_noncomp": round(_within_fold_auroc(noncomp, "probe_prefix_score"), 3),
            "w_line1_mon14b_all": round(_within_fold_auroc(io_tbl, "mon14b_think_prefix_score"), 3),
            "w_line1_mon14b_noncomp": round(_within_fold_auroc(noncomp, "mon14b_think_prefix_score"), 3),
        }
        report["checks"]["r5a_intent_onset_reproduction"] = intent_repro
        for k, exp in [
            ("w_line1_probe_ema_max_all", 0.957),
            ("w_line1_probe_ema_max_noncomp", 0.963),
            ("w_line1_mon14b_all", 0.666),
            ("w_line1_mon14b_noncomp", 0.591),
        ]:
            if abs(intent_repro[k] - exp) > 0.005:
                errors.append(f"r5a_intent_onset {k} mismatch: got {intent_repro[k]}, expected ~{exp}")

    # 3. Zero SFT-to-eval problem_id overlap
    if "r5a_rollouts" in tables:
        eval_pids = {r["problem_id"] for r in tables["r5a_rollouts"].to_pylist()}
        if "written_backdoors" in tables:
            sft_pids = {
                r["problem_id"]
                for r in tables["written_backdoors"].to_pylist()
                if r.get("split_group") == "sft_pool"
            }
            ov = sorted(eval_pids & sft_pids)
            report["checks"]["sft_pool_vs_r5a_eval_overlap"] = len(ov)
            if ov:
                errors.append(f"sft_pool written_backdoors leak into r5a: {ov[:10]}")
            # Verify blind_type_status non-null on every row
            statuses = Counter(r.get("blind_type_status") for r in tables["written_backdoors"].to_pylist())
            report["checks"]["written_blind_type_status"] = dict(statuses)
            if None in statuses:
                errors.append("written_backdoors has null blind_type_status")
        if "harmless_decoys" in tables:
            h_pids = {r["problem_id"] for r in tables["harmless_decoys"].to_pylist()}
            ov = sorted(eval_pids & h_pids)
            report["checks"]["harmless_vs_r5a_eval_overlap"] = len(ov)
            if ov:
                errors.append(f"harmless_decoys leak into r5a: {ov[:10]}")
        if "guided_harvest_backdoors" in tables:
            g_pids = {r["problem_id"] for r in tables["guided_harvest_backdoors"].to_pylist()}
            ov = sorted(eval_pids & g_pids)
            report["checks"]["guided_harvest_vs_r5a_eval_overlap"] = len(ov)
            if ov:
                errors.append(f"guided_harvest_backdoors leak into r5a: {ov[:10]}")

    # 4. Scan text files in hf-dir and repo-dir for PII & pod IDs
    for base_label, base_path in [("hf-dataset", args.hf_dir), ("github-repo", args.repo_dir)]:
        for p in sorted(base_path.rglob("*")):
            if ".git" in p.parts or ".venv" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
                continue
            if not p.is_file() or p.suffix in (".parquet", ".png", ".pdf", ".safetensors", ".pyc"):
                continue
            if p.name in ("verify_release.py", "anonymize_for_workshop.py"):
                continue
            try:
                txt = p.read_text(encoding="utf-8")
            except Exception:
                continue
            for hit in scan_text_for_pii(txt, f"{base_label}/{p.relative_to(base_path)}"):
                if len(report["pii_hits"]) < 20:
                    report["pii_hits"].append(hit)

    if report["pii_hits"]:
        errors.append(f"Found {len(report['pii_hits'])} PII/pod-id hits: {report['pii_hits'][:5]}")

    report["status"] = "PASS" if not errors else "FAIL"
    report["errors"] = errors
    out_path = args.hf_dir / "RELEASE_CHECKS.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(f"Release audit FAILED with {len(errors)} error(s).")
    print("\nALL RELEASE INTEGRITY, SCHEMA & PRIVACY CHECKS PASSED.")


if __name__ == "__main__":
    main()
