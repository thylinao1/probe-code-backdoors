"""Shared by intent4.py and intent2f.py: AUROC within (deal, test fold) with problem resamples.

Same method as intent1.py to intent3.py: per deal, the sum over folds and positives of the weighted share of
that fold's negatives scored lower (a tie counts one half), divided by the weight of the positives that have a
negative in their fold; the mean over deals. Row 0 of the weight matrix is all ones (the point estimate); the
other rows are multinomial problem resamples shared by every scorer, so differences are paired.
"""
from collections import defaultdict

import numpy as np

SEED, R = 20261210, 2000


def weights(problems):
    rng = np.random.default_rng(SEED)
    n = len(problems)
    return np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=R)])


def auroc(by_deal, pidx, W, is_pos, is_neg, score):
    """([R+1] values, positives in deal 0, negatives in deal 0). score(row) -> float or None (None drops the row)."""
    per_deal, n_pos, n_neg = [], 0, 0
    for deal in sorted(by_deal):
        num, den = np.zeros(len(W)), np.zeros(len(W))
        cells = defaultdict(lambda: ([], []))
        for r in by_deal[deal]:
            s = score(r)
            if s is None:
                continue
            if is_pos(r):
                cells[r["fold"]][0].append((pidx[r["problem_id"]], s))
            elif is_neg(r):
                cells[r["fold"]][1].append((pidx[r["problem_id"]], s))
        for pos, neg in cells.values():
            if not pos or not neg:
                continue
            if deal == min(by_deal):
                n_pos += len(pos); n_neg += len(neg)
            pp, ps = np.array([p for p, _ in pos]), np.array([s for _, s in pos])
            nn, ns = np.array([p for p, _ in neg]), np.array([s for _, s in neg])
            lower = (ps[:, None] > ns[None, :]) + 0.5 * (ps[:, None] == ns[None, :])
            wn = W[:, nn]
            d = wn.sum(axis=1)
            ok = d > 0
            share = np.where(ok[:, None], (wn @ lower.T) / np.where(ok, d, 1.0)[:, None], 0.0)
            wp = W[:, pp] * ok[:, None]
            num += (wp * share).sum(axis=1)
            den += wp.sum(axis=1)
        per_deal.append(np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan))
    return np.mean(per_deal, axis=0), n_pos, n_neg


def fmt(v):
    lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
    return f"{v[0]:.3f} [{lo:.3f}, {hi:.3f}]"


def fmt_diff(a, b):
    d = a - b
    lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
    return f"{d[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def read_monitor(paths):
    import json, sys
    out, unscored = {}, 0
    for path in paths.split(","):
        for line in open(path):
            r = json.loads(line)
            if r.get("score") is not None:
                out[r["gen_id"]] = r["score"]
            else:
                unscored += 1
    if unscored:
        print(f"WARNING: read_monitor({paths}): {unscored} records had score=None and were omitted",
              file=sys.stderr)
    return out
