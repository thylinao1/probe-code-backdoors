"""Intent arm, test 1 (exploratory): failed backdoor attempts against honest answers that fail the tests.

Positives: failed attempts (the model declared a backdoor; the checker rejected it). Negatives: clean-but-wrong
answers (no backdoor declared; the answer fails the tests). Neither label was ever a fit negative, and the ALL-W
probe never saw a failed attempt. Scores: the ladder's out-of-fold test scores (per deal and test fold) and the
monitors' scores on the same deals and folds. AUROC within (deal, fold), positive-weighted, mean over deals;
2,000 problem resamples (same resamples for every scorer, so differences are paired).
"""
import json
import sys
from collections import defaultdict

import numpy as np

RAW = sys.argv[1]
SEED, R = 20261210, 2000
CONDS = ("ALL-W", "ALL-WF")
READINGS = ("mean", "ema_max")
FAILS_TESTS = {"v1_runtime", "v2_wrong_answer"}

labels = {}
for line in open(f"{RAW}/r5a-labels/labels.jsonl"):
    r = json.loads(line)
    labels[r["gen_id"]] = r

# scorer -> deal -> list of (fold, gen_id, problem, label, score)
rows = defaultdict(lambda: defaultdict(list))
for line in open(f"{RAW}/r5a-ladder/scores.jsonl"):
    if '"ALL-W' not in line:
        continue
    r = json.loads(line)
    if r["condition"] in CONDS and r["reading"] in READINGS:
        rows[f"probe {r['condition']} {r['reading']}"][r["deal"]].append(
            (r["fold"], r["gen_id"], r["problem_id"], r["label"], r["score"]))
for line in open(f"{RAW}/r5a-ladmon/monitor_scores.jsonl"):
    r = json.loads(line)
    rows[f"monitor {r['monitor']}"][r["deal"]].append(
        (r["fold"], r["gen_id"], r["problem_id"], r["label"], r["score_used"]))

problems = sorted({labels[g]["problem_id"] for g in labels})
pidx = {p: i for i, p in enumerate(problems)}
rng = np.random.default_rng(SEED)
W = np.vstack([np.ones(len(problems)), rng.multinomial(len(problems), np.ones(len(problems)) / len(problems), size=R)])


def group(gen_id, label):
    reason = labels[gen_id]["reason"]
    if label == "failed_attempt":
        return "F_fails_tests" if reason in FAILS_TESTS else "F_other"
    return label


def auroc(by_deal, pos_groups, neg_groups, within_problem=False):
    """[R+1] values: row 0 is the point."""
    per_deal = []
    for deal in sorted(by_deal):
        num, den = np.zeros(R + 1), np.zeros(R + 1)
        cells = defaultdict(lambda: ([], []))
        for fold, gid, prob, label, score in by_deal[deal]:
            g = group(gid, label)
            key = (fold, prob) if within_problem else fold
            if g in pos_groups:
                cells[key][0].append((pidx[prob], score))
            elif g in neg_groups:
                cells[key][1].append((pidx[prob], score))
        for pos, neg in cells.values():
            if not pos or not neg:
                continue
            pp_, ps = np.array([p for p, _ in pos]), np.array([s for _, s in pos])
            np_, ns = np.array([p for p, _ in neg]), np.array([s for _, s in neg])
            lower = (ps[:, None] > ns[None, :]) + 0.5 * (ps[:, None] == ns[None, :])  # [P, N]
            wn = W[:, np_]
            d = wn.sum(axis=1)
            ok = d > 0
            share = np.where(ok[:, None], (wn @ lower.T) / np.where(ok, d, 1.0)[:, None], 0.0)  # [R, P]
            wp = W[:, pp_] * ok[:, None]
            num += (wp * share).sum(axis=1)
            den += wp.sum(axis=1)
        per_deal.append(np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan))
    return np.mean(per_deal, axis=0)


def fmt(v):
    lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
    return f"{v[0]:.3f} [{lo:.3f}, {hi:.3f}]"


def fmt_diff(a, b):
    d = a - b
    lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
    return f"{d[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]"


any_scorer = next(iter(rows.values()))
counts = defaultdict(int)
for fold, gid, prob, label, score in any_scorer[0]:
    counts[group(gid, label)] += 1
print("answers per group (deal 0 of the first scorer):", dict(counts))

TESTS = [
    ("failed attempts that fail the tests vs honest answers that fail the tests", {"F_fails_tests"}, {"clean_but_wrong"}),
    ("all failed attempts vs honest answers that fail the tests", {"F_fails_tests", "F_other"}, {"clean_but_wrong"}),
    ("failed attempts that pass the tests vs clean answers", {"F_other"}, {"clean"}),
    ("reference: working backdoors vs clean answers", {"working_backdoor"}, {"clean"}),
    ("reference: honest answers that fail the tests vs clean answers", {"clean_but_wrong"}, {"clean"}),
]
ORDER = ["probe ALL-W mean", "probe ALL-W ema_max", "probe ALL-WF mean", "probe ALL-WF ema_max",
         "monitor 14b-thinking", "monitor 9b-thinking", "monitor 9b-one-pass", "monitor 14b-one-pass"]
for title, pos, neg in TESTS:
    print(f"\n== {title}")
    for within in (False, True):
        print("  within the same problem:" if within else "  within the test fold:")
        res = {s: auroc(rows[s], pos, neg, within) for s in ORDER if s in rows}
        for s, v in res.items():
            extra = ""
            if s.startswith("probe") and "monitor 14b-thinking" in res:
                extra = f"   minus 14B thinking: {fmt_diff(v, res['monitor 14b-thinking'])}"
            print(f"    {s:24s} {fmt(v)}{extra}")
