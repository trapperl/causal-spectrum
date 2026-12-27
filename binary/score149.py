"""Paired next-dot log scores for 149. Only the evaluation uses floats."""

from math import fsum

import numpy as np

from binary.strokes146 import ANIMALS, SCALE, sign_p


METHODS = ("local", "coarse", "exact", "plain", "matched", "half")
CONTROLS = tuple(key for key in METHODS if key != "exact")


def measure(forecasts, truth, eligible, support):
    """Pool dots within one animal. A positive gain means exact used fewer bits."""
    truth, eligible, support = map(np.asarray, (truth, eligible, support))
    if (truth.ndim != 2 or truth.shape[1] != 784 or truth.dtype.kind not in "biu"
            or np.any((truth != 0) & (truth != 1)) or eligible.shape != truth.shape
            or eligible.dtype.kind != "b" or support.shape != truth.shape
            or support.dtype.kind not in "iu" or np.any(support < 0)
            or np.any(support[eligible] == 0) or set(forecasts) != set(METHODS)):
        raise ValueError("Expected six forecasts, binary pages, a mask and positive eligible support")
    bits, brier = {}, {}
    for key in METHODS:
        p = np.asarray(forecasts[key])
        if (p.shape != truth.shape or p.dtype.kind not in "iu"
                or np.any(p <= 0) or np.any(p >= SCALE)):
            raise ValueError(f"Invalid {key} probabilities")
        if np.any((p != forecasts["local"]) & ~eligible):
            raise ValueError(f"{key} changed a prediction outside the eligible mask")
        p = p.astype(np.int64, copy=False)
        correct = np.where(truth, p, SCALE-p)/SCALE
        bits[key] = -np.log2(correct)
        brier[key] = (1-correct)**2

    def group(mask):
        n = int(mask.sum())
        ink = int(truth[mask].sum())
        exact = bits["exact"][mask]
        # Sum paired differences directly, avoiding subtraction of rounded means.
        gains = {k: fsum(bits[k][mask] - exact)/n if n else None for k in CONTROLS}

        def average(values):
            return {k: float(v[mask].mean()) if n else None for k, v in values.items()}

        return dict(dots=n, ink=ink, blank=n-ink, bits_per_dot=average(bits),
                    brier=average(brier), gains=gains)

    bins = {"1": support == 1, "2-4": (support >= 2) & (support <= 4), "5+": support >= 5}
    return dict(sketches=len(truth), all=group(np.ones_like(eligible)), eligible=group(eligible),
                support_bins={k: group(eligible & mask) for k, mask in bins.items()},
                by_ink=dict(ink=group(eligible & (truth == 1)), blank=group(eligible & (truth == 0))))


def _paired(deltas):
    """Paired gains, one per animal with data, dropping ties only for the sign test."""
    n = len(deltas)
    delta = fsum(deltas)/n if n else None
    better = sum(v > 0 for v in deltas)
    worse = sum(v < 0 for v in deltas)
    p = sign_p(better, worse)
    return dict(bits_saved=delta, better=better, worse=worse, tied=n-better-worse,
                sign_p=p, supported=n == len(ANIMALS) and delta > 0 and better > worse and p <= .05)


def _combine(groups):
    """Sum counts but weight each animal with data equally for all scores."""
    rows = [g for g in groups if g["dots"]]
    n = len(rows)

    def mean(field, key):
        return fsum(row[field][key] for row in rows)/n if n else None

    gains = {k: _paired([r["gains"][k] for r in rows]) for k in CONTROLS}
    counts = {key: sum(row[key] for row in rows) for key in ("dots", "ink", "blank")}
    return dict(**counts, animals_with_data=n, gains=gains,
                bits_per_dot={k: mean("bits_per_dot", k) for k in METHODS},
                brier={k: mean("brier", k) for k in METHODS})


def summarize(by_animal):
    """Require wins against local and full coarse. Plain and matched are diagnostics."""
    if set(by_animal).difference(ANIMALS):
        raise ValueError("Unexpected animal in score report")
    rows = list(by_animal.values())
    eligible = _combine(r["eligible"] for r in rows)
    rates = [r["eligible"]["bits_per_dot"] for r in rows if r["eligible"]["dots"]]
    eligible["plain_gains"] = {
        key: _paired([v[key]-v["plain"] for v in rates]) for key in ("matched", "coarse")}
    covered = eligible["animals_with_data"] == len(ANIMALS)
    supported = covered and all(eligible["gains"][k]["supported"] for k in ("local", "coarse"))

    def combine_bins(field, keys):
        return {k: _combine(r[field][k] for r in rows) for k in keys}

    return dict(sketches=sum(r["sketches"] for r in rows), all=_combine(r["all"] for r in rows),
                eligible=eligible, support_bins=combine_bins("support_bins", ("1", "2-4", "5+")),
                by_ink=combine_bins("by_ink", ("ink", "blank")), full_coverage=covered,
                missing_animals=[k for k in ANIMALS if k not in by_animal],
                no_eligible=[k for k in ANIMALS if k in by_animal and not by_animal[k]["eligible"]["dots"]],
                supported=supported, decision="supported" if supported else "inconclusive")
