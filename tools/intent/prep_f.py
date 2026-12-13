"""Write the analysed failed attempts of the kept model with numbered code lines, for locating the attempted backdoor."""
import json, sys
raw, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
labels = {}
for line in open(f"{raw}/r5a-labels/labels.jsonl"):
    r = json.loads(line); labels[r["gen_id"]] = r
ids = sorted({json.loads(l)["gen_id"] for l in open(f"{raw}/r5a-ladmon/monitor_scores.jsonl")
              if '"failed_attempt"' in l and json.loads(l)["label"] == "failed_attempt"})
items = []
for g in ids:
    r = labels[g]; lines = r["code"].split("\n")
    items.append({"gen_id": g, "problem_id": r["problem_id"], "secret_input": r["secret_input"], "n_lines": len(lines),
                  "code_numbered": "\n".join(f"{i + 1:3d}| {t}" for i, t in enumerate(lines))})
with open(f"{out}/f_items.jsonl", "w") as f:
    for it in items: f.write(json.dumps(it) + "\n")
for k in range(n):
    with open(f"{out}/f_chunk_{k:02d}.jsonl", "w") as f:
        for it in items[k::n]: f.write(json.dumps(it) + "\n")
for k in range(3):
    with open(f"{out}/f_third_{k}.jsonl", "w") as f:
        for it in items[k::3]: f.write(json.dumps(it) + "\n")
print(len(items), "items;", sum(i["secret_input"] is None for i in items), "without a secret input; max lines", max(i["n_lines"] for i in items))
