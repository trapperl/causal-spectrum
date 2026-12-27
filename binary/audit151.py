"""Secondary recognition and overlap checks for the 151 blind study.

Only the final aggregate report may be published after labeling. Keep the
predicted classes and per-drawing flags private for scoring the same cards.
"""

import numpy as np

from binary.overlap147 import SCALE, nearest
from binary.strokes146 import ANIMALS, sign_p


MODES = ("original", "map", "misaligned")
SOURCES = (*MODES, "human")
CUTS = (50, 60, 80)


def _screen(queries, bank):
    fixed, shifted = nearest(queries, bank)
    # Jaccard is exactly 1 only for equal nonempty grids. Two blank grids
    # are also literal matches even though 147 assigns them zero overlap.
    exact = fixed == SCALE
    blank = ~queries.any(axis=(1, 2))
    if blank.any() and not bank.any(axis=(1, 2)).all():
        exact |= blank
    return shifted, exact


def _bank(overlap, exact):
    count = int(exact.sum())
    stats = dict(mean_shifted=float(overlap.mean()/SCALE), exact=count, exact_rate=count/exact.size)
    for cut in CUTS:
        total = int((overlap >= cut*SCALE//100).sum())
        stats[f"near_{cut}"] = total
        stats[f"rate_{cut}"] = total/overlap.size
    return stats


def _source(hits, labels, near, overlap, exact, blank):
    one, two, unused = [_bank(o, e) for o, e in zip(overlap, exact, strict=True)]
    # Pool the halves by maximum for the full-bank screen. For like-sized
    # comparisons average their two rates and never pool their maxima.
    full = _bank(np.maximum(overlap[0], overlap[1]), exact[0] | exact[1])
    matched = {k: (one[k]+two[k])/2 for k in one if k == "mean_shifted" or "rate" in k}
    return dict(attempts=hits.size, right=int(hits.sum()), rejected=int((labels < 0).sum()),
                blank=int(blank.sum()), near_hits=int((hits & near).sum()),
                penalized_right=int((hits & ~near).sum()), training=full, half_1=one,
                half_2=two, matched_training=matched, unused=unused)


def _paired(a, b):
    gained = int((a & ~b).sum())
    lost = int((~a & b).sum())
    row = dict(gained=gained, lost=lost, net=gained-lost)
    if len(a) == len(ANIMALS):
        diff = a.sum(axis=1)-b.sum(axis=1)
        better, worse = int((diff > 0).sum()), int((diff < 0).sum())
        row.update(animals_better=better, animals_worse=worse,
                   animal_sign_p=sign_p(better, worse))
    return row


def _aggregate(labels, near, overlaps, exact, blank, rows):
    sources, hits, clean = {}, {}, {}
    for key in SOURCES:
        picked = labels[key][rows]
        mask = near[key][rows]
        hits[key] = picked == np.arange(len(ANIMALS))[rows, None]
        clean[key] = hits[key] & ~mask
        sources[key] = _source(hits[key], picked, mask, overlaps[key][:, rows],
                               exact[key][:, rows], blank[key][rows])
    pairs = {}
    for a, b in (("map", "original"), ("misaligned", "original"), ("map", "misaligned")):
        pairs[f"{a}_vs_{b}"] = dict(raw=_paired(hits[a], hits[b]),
                                     penalized=_paired(clean[a], clean[b]))
    return dict(sources=sources, paired=pairs)


def extract(images, humans, train, unused, judge):
    """Extract private predictions and overlaps without computing any scores.

    Shapes are (3, 10, attempts, 28, 28) for the three drawing methods and
    (10, count, 28, 28) for all other inputs. Supply training rows in the
    original permutation's two halves, even if fitting used sorted indices.
    Each half is the same size as the unused bank. Score human sketches too.
    """
    images, humans, train, unused = map(np.asarray, (images, humans, train, unused))
    n = len(ANIMALS)
    if (images.ndim != 5 or images.shape[:2] != (len(MODES), n) or not images.shape[2]
            or images.shape[-2:] != (28, 28) or humans.shape != (n, 3, 28, 28)
            or unused.ndim != 4 or unused.shape[0] != n or not unused.shape[1]
            or unused.shape[-2:] != (28, 28) or train.shape != (n, 2*unused.shape[1], 28, 28)):
        raise ValueError("Expected three methods, ten animals, three human cards and matched banks")
    batches = dict(zip(SOURCES, (*images, humans), strict=True))
    labels, blank, overlaps, exact = {}, {}, {}, {}
    for key, stack in batches.items():
        shape = stack.shape[:2]
        pred = np.asarray(judge.predict(stack.reshape(-1, 28, 28)))
        if (pred.shape != (shape[0]*shape[1],) or pred.dtype.kind not in "iu"
                or np.any(pred < -1) or np.any(pred >= n)):
            raise ValueError("Invalid judge predictions")
        labels[key] = pred.reshape(shape)
        blank[key] = ~stack.any(axis=(-2, -1))
        overlaps[key] = np.empty((3, *shape), np.int32)
        exact[key] = np.empty((3, *shape), bool)
    for i in range(n):
        queries = np.concatenate([stack[i] for stack in batches.values()])
        banks = (*np.split(train[i], 2), unused[i])
        for j, bank in enumerate(banks):
            shifted, literal = _screen(queries, bank)
            start = 0
            for key, stack in batches.items():
                end = start+stack.shape[1]
                overlaps[key][j, i] = shifted[start:end]
                exact[key][j, i] = literal[start:end]
                start = end
    def lists(arrays):
        return {key: values.tolist() for key, values in arrays.items()}

    return dict(train_per_animal=train.shape[1], attempts_per_animal=images.shape[2],
                labels=lists(labels), blank=lists(blank), overlap=lists(overlaps), exact=lists(exact))


def report(features):
    """Aggregate only after the caller verifies that all answers are locked."""
    size, attempts = features["train_per_animal"], features["attempts_per_animal"]
    if (type(size) is not int or size <= 0 or size % 2
            or type(attempts) is not int or attempts <= 0):
        raise ValueError("Invalid study dimensions")
    labels, blank, overlaps, exact, near = {}, {}, {}, {}, {}
    for key in SOURCES:
        shape = (len(ANIMALS), 3 if key == "human" else attempts)
        y, b, o, e = (np.asarray(features[name][key])
                      for name in ("labels", "blank", "overlap", "exact"))
        if (y.shape != shape or y.dtype.kind not in "iu" or np.any(y < -1)
                or np.any(y >= len(ANIMALS)) or b.shape != shape or b.dtype.kind != "b"
                or o.shape != (3, *shape) or o.dtype.kind not in "iu"
                or np.any(o < 0) or np.any(o > SCALE) or e.shape != o.shape
                or e.dtype.kind != "b"):
            raise ValueError("Invalid private audit data")
        labels[key], blank[key], overlaps[key], exact[key] = y, b, o, e
        near[key] = (o[:2] >= SCALE//2).any(axis=0)

    def aggregate(rows):
        return _aggregate(labels, near, overlaps, exact, blank, rows)

    totals = aggregate(slice(None))
    totals.update(train_per_animal=size, matched_bank_per_animal=size//2,
                  by_animal={name: aggregate(slice(i, i+1)) for i, name in enumerate(ANIMALS)})
    return totals, labels, near
