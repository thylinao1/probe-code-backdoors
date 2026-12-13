"""Derived label runs with the failed attempts' prefixes at the fixed fractions (for the monitor job).

The prefix of an answer is the first prefix_chars characters of its label code (positions.jsonl of the
first-part tool). Before writing anything, the rule is checked against the tool's own derived runs: every
working backdoor and clean answer there must have exactly code[:prefix_chars] as its code.
"""
import json, sys
from pathlib import Path

runs = Path(sys.argv[1]); half = runs / sys.argv[2]; new = sys.argv[3]
labels = {}
for line in open(runs / "r5a-labels" / "labels.jsonl"):
    r = json.loads(line); labels[r["gen_id"]] = r
pos = [json.loads(l) for l in open(half / "positions.jsonl")]
for tag, key in (("f025", "0.25"), ("f050", "0.5"), ("f075", "0.75")):
    old = runs / f"{half.name}-{tag}-labels"
    derived = {}
    for line in open(old / "labels.jsonl"):
        r = json.loads(line); derived[r["gen_id"]] = r
    checked = 0
    for p in pos:
        if p["gen_id"] in derived:
            want = labels[p["gen_id"]]["code"][:p["prefix_chars"][key]] if p["code_matches_body"] else None
            got = derived[p["gen_id"]]["code"]
            if p["code_matches_body"] and want != got:
                sys.exit(f"{tag} {p['gen_id']}: the character rule does not reproduce the tool's prefix")
            checked += 1
    extra = sorted(k for k in next(iter(derived.values())) if k not in labels[next(iter(derived))])
    out = runs / f"{new}-{tag}-labels"; out.mkdir()
    n = skipped = 0
    with open(out / "labels.jsonl", "w") as f:
        for p in pos:
            if p["label"] != "failed_attempt":
                continue
            if not p["code_matches_body"] or p["cuts"][key] == 0:
                skipped += 1; continue
            r = dict(labels[p["gen_id"]])
            prefix = r["code"][:p["prefix_chars"][key]]
            sample = derived[next(iter(derived))]["prefix"]
            r["code"] = prefix
            r["prefix"] = {**sample, "fraction": float(key), "cut": p["cuts"][key], "n_code_tokens": p["n_code_tokens"], "chars": len(prefix)} if isinstance(sample, dict) else sample
            f.write(json.dumps(r) + "\n"); n += 1
    s = json.load(open(old / "summary.json")); s["derived_from"] = {"by": "make_f_runs.py", "positions": str(half / "positions.jsonl"), "fraction": float(key), "labels": "failed_attempt only"}
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    print(tag, "rule checked on", checked, "derived records; extra fields in derived records:", extra, "; prefix field sample:", json.dumps(derived[next(iter(derived))]["prefix"])[:200], "; written", n, "skipped", skipped)
