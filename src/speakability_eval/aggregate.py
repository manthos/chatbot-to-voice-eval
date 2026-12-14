"""Distribution summaries: median and lower percentiles, not only a mean."""

from __future__ import annotations

import statistics
from collections.abc import Sequence

from .scoring import DURATION_PERCENTILES, LOWER_PERCENTILES


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0..100) of a non-empty sequence."""
    xs = sorted(values)
    if not xs:
        raise ValueError("percentile of an empty sequence")
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def describe(values: Sequence[float], flagged: Sequence[bool] | None = None) -> dict:
    """Summary of scores; `flagged` marks which entries count as flagged."""
    if not values:
        return {"n": 0}
    out: dict = {
        "n": len(values),
        "mean": round(statistics.fmean(values), 4),
        "median": round(statistics.median(values), 4),
    }
    for q in LOWER_PERCENTILES:
        out[f"p{q}"] = round(percentile(values, q), 4)
    out["min"] = round(min(values), 4)
    if flagged is not None:
        out["flagged"] = sum(flagged)
        out["share_flagged"] = round(sum(flagged) / len(values), 4)
    return out


def describe_seconds(values: Sequence[float]) -> dict:
    """Distribution of estimated spoken seconds; the upper tail matters here."""
    if not values:
        return {"n": 0}
    out: dict = {
        "n": len(values),
        "total": round(sum(values), 2),
        "mean": round(statistics.fmean(values), 2),
        "median": round(statistics.median(values), 2),
    }
    for q in DURATION_PERCENTILES:
        out[f"p{q}"] = round(percentile(values, q), 2)
    out["max"] = round(max(values), 2)
    out["min"] = round(min(values), 2)
    return out
