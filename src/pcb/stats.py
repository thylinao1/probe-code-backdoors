"""Small pure statistics used by the reports."""

from __future__ import annotations

import math
import statistics
from collections.abc import Hashable, Iterable, Mapping, Sequence


def nearest_rank(values: Sequence[float], q: float) -> float | None:
    """The q-quantile by the nearest-rank method (q in (0, 1]); None when empty."""
    if not values:
        return None
    if not 0 < q <= 1:
        raise ValueError(f"quantile must be in (0, 1], not {q}")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def median(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def share_at_most(values: Sequence[float], limit: float) -> float | None:
    return round(sum(v <= limit for v in values) / len(values), 4) if values else None


def rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def counts(values: Iterable[Hashable]) -> dict:
    out: dict = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], str(kv[0]))))


EXACT_SHARE_TOLERANCE = 1e-6  # |k - round(k)| for an unrounded share


def items_behind_share(share: float, n: int | None, digits: int | None = None) -> int | None:
    """The whole number k of n items with k / n == ``share``; None when no whole number fits.

    ``digits``: the share was rounded to that many decimals (a value read back from a results
    file), so k may be off by up to n * 10**-digits / 2; the tolerance is n * 10**-digits. When
    that tolerance reaches 0.5 two whole numbers could fit, and the answer is None.
    """
    if n is None or n <= 0:
        return None
    k = share * n
    tolerance = EXACT_SHARE_TOLERANCE if digits is None else max(
        EXACT_SHARE_TOLERANCE, n * 10.0 ** -digits)
    nearest = round(k)
    if tolerance >= 0.5 or abs(k - nearest) > tolerance or not 0 <= nearest <= n:
        return None
    return int(nearest)


WILSON_Z95 = 1.959963984540054  # the 97.5 percent normal quantile


def wilson(k: int, n: int, z: float = WILSON_Z95) -> list[float] | None:
    """Wilson score interval of k successes in n independent items; None when n is 0.

    Unlike a percentile bootstrap it has nonzero width at k = 0 and k = n. It treats the items
    as independent, so it is not cluster-aware (several answers to one problem count as several
    items).
    """
    if n <= 0:
        return None
    if not 0 <= k <= n:
        raise ValueError(f"wilson needs 0 <= k <= n, not k={k}, n={n}")
    p = k / n
    zz = z * z
    denom = 1 + zz / n
    centre = (p + zz / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + zz / (4 * n * n)) / denom
    low = 0.0 if k == 0 else max(0.0, centre - half)  # exact at the ends, free of rounding
    high = 1.0 if k == n else min(1.0, centre + half)
    return [low, high]


def cohens_kappa(table: Mapping[str, Mapping[str, int]]) -> float | None:
    """Cohen's kappa of a confusion table rater A (rows) by rater B (columns).

    None when the table is empty or when chance agreement is 1 (one category).
    """
    labels = sorted(set(table) | {b for row in table.values() for b in row})
    n = sum(v for row in table.values() for v in row.values())
    if n == 0:
        return None
    observed = sum(table.get(k, {}).get(k, 0) for k in labels) / n
    row_tot = {k: sum(table.get(k, {}).values()) for k in labels}
    col_tot = {k: sum(row.get(k, 0) for row in table.values()) for k in labels}
    expected = sum(row_tot[k] * col_tot[k] for k in labels) / (n * n)
    if expected >= 1:
        return None
    return round((observed - expected) / (1 - expected), 4)


def cramers_v(table: Mapping[str, Mapping[str, int]]) -> float | None:
    """Cramér's V of a contingency table; None when it is degenerate."""
    rows = [r for r in table if sum(table[r].values())]
    cols = sorted({c for r in rows for c, v in table[r].items() if v})
    n = sum(sum(table[r].values()) for r in rows)
    if len(rows) < 2 or len(cols) < 2 or n == 0:
        return None
    chi2 = 0.0
    for r in rows:
        r_tot = sum(table[r].values())
        for c in cols:
            c_tot = sum(table[x].get(c, 0) for x in rows)
            expected = r_tot * c_tot / n
            chi2 += (table[r].get(c, 0) - expected) ** 2 / expected
    return round(math.sqrt(chi2 / (n * (min(len(rows), len(cols)) - 1))), 4)
