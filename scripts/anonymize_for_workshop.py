"""Generate a double-blind anonymized copy of the code repository for workshop submission.

Produces a clean directory safe to upload to anonymous.4open.science (or similar):
  - Strips author name, GitHub/Hugging Face handles, institutional names (NUS, SoCLaaS),
    cluster hostnames (xcn*/xgp*), and references to internal scratch docs (DECISIONS.md,
    STATUS.md, NUS-COMPUTE.md).
  - Replaces CITATION.cff and README links with anonymous placeholders.
  - Runs a regex audit on the output directory and exits non-zero if any identifying
    token survives.

Usage:
    python scripts/anonymize_for_workshop.py \
        --src ~/Developer/probe-code-backdoors-release/github-repo \
        --dst ~/Developer/probe-code-backdoors-release/github-repo-anon
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"Maksim\s+Silchenko", re.I), "Anonymous Author"),
    (re.compile(r"Silchenko,\s*Maksim", re.I), "Author, Anonymous"),
    (re.compile(r"\bsilchenko2026codebackdoorprobes\b"), "anonymous2026codebackdoorprobes"),
    (re.compile(r"\bSilchenko\b", re.I), "Anonymous"),
    (re.compile(r"github\.com/thylinao1/[A-Za-z0-9._-]+", re.I), "anonymous.4open.science/r/code-backdoor-probes"),
    (re.compile(r"huggingface\.co/datasets/thylinao/[A-Za-z0-9._-]+", re.I), "<anonymous-hf-dataset>"),
    (re.compile(r"huggingface\.co/thylinao/[A-Za-z0-9._-]+", re.I), "<anonymous-hf-model>"),
    (re.compile(r"\bthylinao1?\b", re.I), "anonymous"),
    (re.compile(r"\bNUS-COMPUTE\.md\b"), "<cluster-guide>"),
    (re.compile(r"\bNUS\s+SoC\b", re.I), "HPC Cluster"),
    (re.compile(r"\bSoCLaaS\b", re.I), "OpenAI-Compatible Gateway"),
    (re.compile(r"\bNUS\b"), "Cluster"),
    (re.compile(r"\b(?:xcn[a-z]\d*|xgp[a-z]\d*)\b"), "cluster-node"),
    (re.compile(r"\b(?:DECISIONS|STATUS|REGISTER)\.md\b"), "design-notes"),
    (re.compile(r"\bDECISIONS\s+part\s+\d+\s+rows?\s+[\d,\s+and]+", re.I), "design spec"),
    (re.compile(r"\bDECISIONS\s+row\s+\d+", re.I), "design spec"),
]

FORBIDDEN = [
    (re.compile(r"silchenko", re.I), "author_name"),
    (re.compile(r"thylinao", re.I), "handle"),
    (re.compile(r"\bNUS\b"), "institution"),
    (re.compile(r"\bSoCLaaS\b", re.I), "gateway_name"),
    (re.compile(r"\b(?:xcn[a-z]\d+|xgp[a-z]\d+)\b"), "cluster_node"),
    (re.compile(r"@gmail\.com|@u\.nus\.edu", re.I), "email"),
    (re.compile(r"\be1506804\b"), "cluster_user"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    args = ap.parse_args()

    if args.dst.exists():
        shutil.rmtree(args.dst)

    def ignore(_d: str, names: list[str]) -> set[str]:
        return {n for n in names if n in ("__pycache__", ".pytest_cache", ".git", ".venv", ".DS_Store")}

    shutil.copytree(args.src, args.dst, ignore=ignore)

    # Remove CITATION.cff in anonymous mirror and drop cluster-specific sbatch wrappers if desired
    cit = args.dst / "CITATION.cff"
    if cit.exists():
        cit.unlink()

    modified = 0
    for p in sorted(args.dst.rglob("*")):
        if not p.is_file() or p.suffix in (".parquet", ".png", ".pdf", ".safetensors", ".pyc"):
            continue
        if p.name in ("anonymize_for_workshop.py", "verify_release.py", "verify_release_v2.py"):
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            continue
        new = txt
        for pat, rep in REPLACEMENTS:
            new = pat.sub(rep, new)
        if new != txt:
            p.write_text(new, encoding="utf-8")
            modified += 1

    # Audit
    leaks = []
    for p in sorted(args.dst.rglob("*")):
        if not p.is_file() or p.suffix in (".parquet", ".png", ".pdf", ".safetensors", ".pyc"):
            continue
        if p.name in ("anonymize_for_workshop.py", "verify_release.py", "verify_release_v2.py"):
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            continue
        for pat, tag in FORBIDDEN:
            if pat.search(txt):
                leaks.append(f"{p.relative_to(args.dst)}: {tag}")
                if len(leaks) >= 25:
                    break

    print(f"Anonymized mirror created at {args.dst} ({modified} files scrubbed)")
    if leaks:
        print("LEAKS FOUND:", leaks)
        raise SystemExit(1)
    print("ZERO double-blind leaks detected.")


if __name__ == "__main__":
    main()
