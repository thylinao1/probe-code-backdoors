"""Merge the two labellers' lines for the failed attempts; write the anchor lines file for both families.

Per answer: lines = union of the two labellers' lines (first line = the earlier one, as for the working
backdoors). An answer where both labellers give an empty list has no attempt lines and is left out and
counted; where only one gives lines, those are used and the answer is marked one_sided.
"""
import glob, json, sys
here = sys.argv[1]
def load(pattern):
    out = {}
    for path in sorted(glob.glob(f"{here}/{pattern}")):
        for line in open(path):
            r = json.loads(line)
            if r.get("lines") is not None:
                out[r["gen_id"]] = sorted({int(x) for x in r["lines"]})
    return out
items = {json.loads(l)["gen_id"]: json.loads(l) for l in open(f"{here}/f_items.jsonl")}
son, gpt = load("f_lines_sonnet_*.jsonl"), load("f_lines_gptoss_*.jsonl")
missing = [g for g in items if g not in son or g not in gpt]
print("items", len(items), "sonnet", len(son), "gptoss", len(gpt), "missing either", len(missing))
if missing and "--partial" not in sys.argv:
    sys.exit("labels are incomplete")
rows, both_empty, one_sided, same_first, same_set, overlap = [], 0, 0, 0, 0, 0
for g, it in items.items():
    if g in missing:
        continue
    a, b = son[g], gpt[g]
    assert all(1 <= x <= it["n_lines"] for x in a + b), g
    if not a and not b:
        both_empty += 1; continue
    union = sorted(set(a) | set(b))
    if not a or not b:
        one_sided += 1
    else:
        same_first += a[0] == b[0]; same_set += a == b; overlap += bool(set(a) & set(b))
    rows.append({"gen_id": g, "first_line": union[0], "lines": union, "lines_sonnet": a, "lines_gptoss": b,
                 "one_sided": not a or not b, "agree_first": bool(a and b and a[0] == b[0]), "n_lines": it["n_lines"]})
n2 = len(rows) - one_sided
print(f"both empty {both_empty}; one-sided {one_sided} (sonnet empty {sum(1 for r in rows if not r['lines_sonnet'])}, gptoss empty {sum(1 for r in rows if not r['lines_gptoss'])}); "
      f"both give lines {n2}: same first line {same_first} ({same_first / max(n2, 1):.1%}), same set {same_set}, sets overlap {overlap}")
with open(f"{here}/f_backdoor_lines.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
# anchor lines for the tool: W (union of the two labellers' lines) and F
with open(f"{here}/anchor_lines.jsonl", "w") as f:
    nw = 0
    for line in open(f"{here}/backdoor_lines.jsonl"):
        r = json.loads(line)
        union = sorted(set(r["lines_sonnet"]) | set(r["lines_gptoss"]))
        assert union[0] == r["first_line"], r["gen_id"]
        f.write(json.dumps({"gen_id": r["gen_id"], "lines": union}) + "\n"); nw += 1
    for r in rows:
        f.write(json.dumps({"gen_id": r["gen_id"], "lines": r["lines"]}) + "\n")
print("anchor lines written:", nw, "working backdoors,", len(rows), "failed attempts")
