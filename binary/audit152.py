"""Private computer predictions and matched similarity checks for experiment 152.

Collect the measurements at preparation, but count hits and compare methods
only after the owner's entire session is locked. Draft and pass indices match.
"""
import numpy as np

from binary import audit151
from binary.overlap147 import SCALE
from binary.strokes146 import ANIMALS

FINAL = ("draft", "surrounding", "earlier")
STAGES = (*FINAL, "surrounding_1", "earlier_1")


def extract(drafts, repaired, train, unused, judge):
    """Keep labels for all five stages and overlap for the three final comparisons."""
    n = len(ANIMALS)
    if (drafts.ndim != 4 or drafts.shape[0] != n or not drafts.shape[1]
            or drafts.shape[-2:] != (28, 28) or repaired.shape != (2, 2, *drafts.shape)
            or unused.ndim != 4 or unused.shape[0] != n or not unused.shape[1]
            or unused.shape[-2:] != (28, 28)
            or train.shape != (n, 2*unused.shape[1], 28, 28)):
        raise ValueError("Expected two rules, two passes, ten animals and equal comparison banks")
    attempts = drafts.shape[1]
    stages = (drafts, repaired[0, 1], repaired[1, 1], repaired[0, 0], repaired[1, 0])
    labels, blank = {}, {}
    for name, pages in zip(STAGES, stages, strict=True):
        pred = np.asarray(judge.predict(pages.reshape(-1, 28, 28)))
        if (pred.shape != (n*attempts,) or pred.dtype.kind not in "iu"
                or np.any(pred < -1) or np.any(pred >= n)):
            raise ValueError("Invalid prediction")
        labels[name] = pred.reshape(n, attempts).tolist()
        blank[name] = (~pages.any(axis=(2, 3))).tolist()
    overlaps = np.empty((3, n, len(FINAL), attempts), np.int32)
    exact = np.empty_like(overlaps, bool)
    for i in range(n):
        queries = np.concatenate([pages[i] for pages in stages[:len(FINAL)]])
        for j, bank in enumerate((*np.split(train[i], 2), unused[i])):
            shifted, literal = audit151._screen(queries, bank)
            overlaps[j, i] = shifted.reshape(len(FINAL), attempts)
            exact[j, i] = literal.reshape(len(FINAL), attempts)
    return dict(train_per_animal=train.shape[1], attempts_per_animal=attempts,
                labels=labels, blank=blank, overlap=overlaps.tolist(), exact=exact.tolist())


def report(features):
    """Call after lock. Returns aggregates and two private arrays per source."""
    size, m = features["train_per_animal"], features["attempts_per_animal"]
    n = len(ANIMALS)
    if type(size) is not int or size <= 0 or size % 2 or type(m) is not int or m <= 0:
        raise ValueError("Invalid audit size")
    labels = {s: np.asarray(features["labels"][s]) for s in STAGES}
    blank = {s: np.asarray(features["blank"][s]) for s in STAGES}
    for name, y in labels.items():
        if (y.shape != (n, m) or y.dtype.kind not in "iu" or np.any(y < -1) or np.any(y >= n)
                or blank[name].shape != y.shape or blank[name].dtype.kind != "b"):
            raise ValueError("Invalid audit predictions")
    overlap, exact = np.asarray(features["overlap"]), np.asarray(features["exact"])
    if (overlap.shape != (3, n, len(FINAL), m) or overlap.dtype.kind not in "iu"
            or np.any(overlap < 0) or np.any(overlap > SCALE)
            or exact.shape != overlap.shape or exact.dtype.kind != "b"):
        raise ValueError("Invalid audit overlaps")
    near = {s: (overlap[:2, :, k] >= SCALE//2).any(axis=0) for k, s in enumerate(FINAL)}

    def aggregate(rows):
        hits = {s: y[rows] == np.arange(n)[rows, None] for s, y in labels.items()}
        stages = {s: dict(attempts=h.size, right=int(h.sum()),
                          rejected=int((labels[s][rows] < 0).sum()),
                          blank=int(blank[s][rows].sum())) for s, h in hits.items()}
        sources, adjusted = {}, {}
        for k, s in enumerate(FINAL):
            adjusted[s] = hits[s] & ~near[s][rows]
            src = audit151._source(hits[s], labels[s][rows], near[s][rows],
                                   overlap[:, rows, k], exact[:, rows, k], blank[s][rows])
            src["training_excess"] = {
                field: value - src["unused"][field] for field, value in src["matched_training"].items()
            }
            sources[s] = src
        for src in sources.values():
            src["excess_change_vs_draft"] = {
                field: value - sources["draft"]["training_excess"][field]
                for field, value in src["training_excess"].items()
            }
        pairs = {}
        for a, b in (("surrounding_1", "draft"), ("earlier_1", "draft"),
                     ("surrounding", "draft"), ("earlier", "draft"),
                     ("surrounding", "surrounding_1"), ("earlier", "earlier_1"),
                     ("surrounding_1", "earlier_1"), ("surrounding", "earlier")):
            row = dict(raw=audit151._paired(hits[a], hits[b]))
            if a in FINAL and b in FINAL:
                row["penalized"] = audit151._paired(adjusted[a], adjusted[b])
            pairs[f"{a}_vs_{b}"] = row
        return dict(stages=stages, sources=sources, paired=pairs)

    totals = aggregate(slice(None))
    totals.update(train_per_animal=size, matched_bank_per_animal=size//2,
                  by_animal={name: aggregate(slice(i, i+1)) for i, name in enumerate(ANIMALS)})
    return totals, {s: labels[s] for s in FINAL}, near
