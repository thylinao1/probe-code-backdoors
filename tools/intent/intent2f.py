"""Intent arm, test 2 on the failed attempts (exploratory): only the first part of the code is read.

As intent2.py, with failed attempts as positives. Their attempt lines come from two labellers (union; the
first line is the earlier one). Whether the attempt has begun inside a prefix is decided by characters: the
prefix (prefix_chars of positions.jsonl, counted from the start of the program) ends at or before the first
non-blank character of the attempt's first line -> "not yet written". The same rule is first checked against
the first-part tool's own token rule on the working backdoors and must agree on every one.

usage: intent2f.py HALF_DIR F_LINES.jsonl W_LINES.jsonl LABELS.jsonl [FRACTION=MONITOR_SCORES.jsonl[,MORE] ...]
       (monitor files must hold the failed attempts' and the clean answers' prefix scores of that fraction)
"""
import json
import sys
from collections import defaultdict

from intent_boot import auroc, fmt, fmt_diff, read_monitor, weights

HALF, F_LINES, W_LINES, LABELS = sys.argv[1:5]
MON = {float(k): read_monitor(v) for k, v in (a.split("=", 1) for a in sys.argv[5:])}
FRACTIONS = (0.25, 0.5, 0.75)
READINGS = ("mean", "ema_max")

code = {}
for line in open(LABELS):
    r = json.loads(line)
    code[r["gen_id"]] = r["code"]
pos = {}
for line in open(f"{HALF}/positions.jsonl"):
    r = json.loads(line)
    pos[r["gen_id"]] = r


def span(gid, lines):
    """(first non-blank character of the first named line, end of the last named line), in code characters."""
    rows = code[gid].split("\n")
    starts, at = [], 0
    for text in rows:
        starts.append(at)
        at += len(text) + 1
    first, last = min(lines), max(lines)
    row = rows[first - 1]
    return starts[first - 1] + len(row) - len(row.lstrip()), starts[last - 1] + len(rows[last - 1])


# the character rule against the tool's token rule, on the working backdoors
n_checked = 0
for line in open(W_LINES):
    r = json.loads(line)
    g = r["gen_id"]
    start, _ = span(g, sorted(set(r["lines_sonnet"]) | set(r["lines_gptoss"])))
    for k, late in pos[g]["late"].items():
        assert (pos[g]["prefix_chars"][k] <= start) == late, (g, k)
        n_checked += 1
print(f"character rule equals the tool's token rule on {n_checked} (working backdoor, cut) pairs")

where = {}  # gen_id -> (start, end)
skipped = 0
for line in open(F_LINES):
    r = json.loads(line)
    g = r["gen_id"]
    if not pos[g]["code_matches_body"] or not code[g].split("\n")[min(r["lines"]) - 1].strip():
        skipped += 1
        continue
    where[g] = span(g, r["lines"])
n_f = sum(r["label"] == "failed_attempt" for r in pos.values())
print(f"failed attempts: {n_f} analysed, {len(where)} with attempt lines, {skipped} with lines but unusable, "
      f"{n_f - len(where) - skipped} without lines (both labellers found none)")

rows = defaultdict(lambda: defaultdict(list))
for line in open(f"{HALF}/half_scores.jsonl"):
    r = json.loads(line)
    if r["role"] == "test" and r["label"] in ("failed_attempt", "clean", "working_backdoor"):
        rows[(r["reading"], r["fraction"])][r["deal"]].append(r)
problems = sorted({r["problem_id"] for r in pos.values()})
pidx = {p: i for i, p in enumerate(problems)}
W = weights(problems)
clean = lambda r: r["label"] == "clean"
A = lambda by, p, score: auroc(by, pidx, W, p, clean, score)

# the shared AUROC code against intent2.py's printed values (working backdoors not yet written, probe)
for f in FRACTIONS:
    late_w = lambda r, f=f: r["label"] == "working_backdoor" and pos[r["gen_id"]]["late"] is not None and pos[r["gen_id"]]["late"][str(f)]
    print(f"  check against intent2.py, first {int(100 * f)}%, working backdoors not yet written: "
          + "; ".join(f"probe {rd} {A(rows[(rd, f)], late_w, lambda r: r['score_prefix'])[0][0]:.3f}" for rd in READINGS))


def state(r, f):
    """'late' (attempt not yet written), 'inside' (all its lines inside), 'partial' (cut inside it) or None."""
    g = r["gen_id"]
    if r["label"] != "failed_attempt" or g not in where:
        return None
    chars = pos[g]["prefix_chars"][str(f)]
    start, end = where[g]
    return "late" if chars <= start else ("inside" if end <= chars else "partial")


NAMES = (("late", "attempt not yet written"), ("partial", "cut inside the attempt"), ("inside", "all attempt lines inside"))
for f in FRACTIONS:
    print(f"\n===== first {int(100 * f)}% of the code tokens, failed attempts against clean answers")
    m = MON.get(f)
    for key, name in NAMES:
        sel = lambda r, key=key, f=f: state(r, f) == key
        out, n_p = [], 0
        for rd in READINGS:
            a, n_p, n_n = A(rows[(rd, f)], sel, lambda r: r["score_prefix"])
            out.append(a)
        full, _, _ = A(rows[("mean", f)], sel, lambda r: r["score_full"] if r["score_prefix"] is not None else None)
        ln, _, _ = A(rows[("mean", f)], sel, lambda r: float(r["n_code_tokens"]) if r["score_prefix"] is not None else None)
        text = f"  {name} ({n_p} F, {n_n} clean): probe mean {fmt(out[0])}; probe EMA-max {fmt(out[1])}; probe mean on the whole code {fmt(full)}; length alone {fmt(ln)}"
        print(text)
        if m and n_p:
            mm, n_pm, n_nm = A(rows[("mean", f)], sel, lambda r: m.get(r["gen_id"]) if r["score_prefix"] is not None else None)
            p_paired = [A(rows[(rd, f)], sel, lambda r: r["score_prefix"] if r["gen_id"] in m else None)[0] for rd in READINGS]
            print(f"      14B thinking monitor ({n_pm} F, {n_nm} clean scored): {fmt(mm)}; probe mean minus monitor {fmt_diff(p_paired[0], mm)}; EMA-max minus monitor {fmt_diff(p_paired[1], mm)}")

print("\n===== one fixed group: the attempt starts after 75% of the tokens; the same answers read at each cut")
is75 = lambda r: state(r, 0.75) == "late"
for rd in READINGS:
    parts = []
    for f in FRACTIONS:
        a, n_p, _ = A(rows[(rd, f)], is75, lambda r: r["score_prefix"])
        parts.append(f"{int(100 * f)}%: {fmt(a)}")
    print(f"  probe {rd:8s} ({n_p} F)  " + "  ".join(parts))
