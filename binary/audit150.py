"""Aggregate whole-sketch resemblance and diversity for experiment 150."""

import numpy as np

from binary.overlap147 import SCALE, nearest


MODES = ("full", "fast", "random", "ink", "shuffled", "map")
CUTS = (40, 50, 60, 80)
FIELDS = ("attempts", "exact", "duplicates", "blank", "train_sum", "unused_sum",
          "train_40", "train_50", "train_60", "train_80", "unused_50", "ink")


def measure(drawings, train, unused):
    """Audit a single animal and training set. Only the flags are per draw.

    Every method, including random, is compared to the full 128-row bank.
    Exact matches use literal binary grids, even when a training grid is
    blank. Jaccard is zero for blank queries. Repeats after the first in a
    mode count as duplicates. Sums use 147's shifted integer millionths.
    """
    drawings, train, unused = map(np.asarray, (drawings, train, unused))
    if (drawings.ndim != 4 or drawings.shape[0] != len(MODES)
            or not drawings.shape[1] or drawings.shape[2:] != (28, 28)):
        raise ValueError("Expected six nonempty batches of 28 by 28 drawings")
    if train.shape != (128, 28, 28) or unused.shape != train.shape:
        raise ValueError("Expected 128 training and 128 unused sketches")

    queries = drawings.reshape(-1, 28, 28)
    seen = nearest(queries, train)[1].reshape(drawings.shape[:2])
    fresh = nearest(queries, unused)[1].reshape(drawings.shape[:2])
    flags = seen >= SCALE//2
    examples = {row.tobytes() for row in train.astype(np.uint8, copy=False)}
    audit = {}
    for j, mode in enumerate(MODES):
        rows = drawings[j].astype(np.uint8, copy=False)
        raw = [row.tobytes() for row in rows]
        audit[mode] = dict(attempts=len(rows), exact=sum(r in examples for r in raw),
                           duplicates=len(rows)-len(set(raw)),
                           blank=int((~rows.any(axis=(1, 2))).sum()),
                           train_sum=int(seen[j].sum(dtype=np.int64)),
                           unused_sum=int(fresh[j].sum(dtype=np.int64)),
                           **{f"train_{p}": int((seen[j] >= p*SCALE//100).sum()) for p in CUTS},
                           unused_50=int((fresh[j] >= SCALE//2).sum()), ink=int(rows.sum()))
    return flags, audit


def combine(rows):
    """Pool additive counts without treating repeats across sets as duplicates."""
    totals = {mode: dict.fromkeys(FIELDS, 0) for mode in MODES}
    for row in rows:
        if row.keys() != totals.keys():
            raise ValueError("Unexpected audit modes")
        for mode, target in totals.items():
            if row[mode].keys() != target.keys():
                raise ValueError("Unexpected audit fields")
            for key, value in row[mode].items():
                if type(value) is not int or value < 0:
                    raise ValueError("Expected nonnegative integer audit totals")
                target[key] += value
    return totals
