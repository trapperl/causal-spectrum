"""Experiment 150. Compare the map against five controls before and after penalties.

All arms start from the same 128 examples. Full gives each weight one. Fast
gives them total weight eight. Random fixes one subset of eight throughout.
Ink, shuffled and map select eight examples.
"""

import numpy as np

from binary.strokes146 import ANIMALS, sign_p


MODES = ("full", "fast", "random", "ink", "shuffled", "map")


def _counts(rows):
    return {k: int(a.sum()) for k, a in zip(MODES, rows, strict=True)}


def _score(rows):
    """Compare the same attempts. A penalty changes a hit to a miss."""
    ref = rows[-1]
    n = ref.size
    gains = {}
    for key, other in zip(MODES[:-1], rows[:-1], strict=True):
        gained = int((ref & ~other).sum())
        lost = int((other & ~ref).sum())
        gains[key] = dict(gained=gained, lost=lost, net=gained-lost, gained_rate=gained/n,
                          lost_rate=lost/n, rate=(gained-lost)/n)
    return dict(right=_counts(rows), gains=gains)


def _group(hits, flags):
    hits, flags = np.moveaxis(hits, -2, 0), np.moveaxis(flags, -2, 0)
    return dict(attempts_per_method=hits[0].size, flagged=_counts(flags),
                flagged_hits=_counts(hits & flags), raw=_score(hits), clean=_score(hits & ~flags))


def _signs(groups, score, control):
    net = [row[score]["gains"][control]["net"] for row in groups]
    helped, hurt = sum(v > 0 for v in net), sum(v < 0 for v in net)
    return helped, hurt, len(net)-helped-hurt, sign_p(helped, hurt)


def summarize(hits, flags):
    """Inputs are boolean arrays ordered by set, animal, method and paired draw.

    All five raw and five clean contrasts are primary. Each set contributes
    one sign after pooling the ten animals for a given contrast. The separate
    animal diagnostic pools all sets and has no role in the support criterion.
    """
    hits, flags = np.asarray(hits), np.asarray(flags)
    if (hits.ndim != 4 or hits.shape != flags.shape or hits.dtype.kind != "b"
            or flags.dtype.kind != "b" or hits.shape[1:3] != (len(ANIMALS), len(MODES))
            or not len(hits) or not hits.shape[-1]):
        raise ValueError("Expected paired boolean arrays of shape (sets, 10, 6, draws)")

    by_set = [_group(h, f) for h, f in zip(hits, flags, strict=True)]
    by_animal = {name: _group(hits[:, i], flags[:, i]) for i, name in enumerate(ANIMALS)}
    total = _group(hits, flags)
    for score in ("raw", "clean"):
        for key, gain in total[score]["gains"].items():
            win, lose, tie, p = _signs(by_set, score, key)
            a, b, c, q = _signs(by_animal.values(), score, key)
            gain.update(sets_helped=win, sets_hurt=lose, sets_tied=tie, set_sign_p=p,
                        animals_helped=a, animals_hurt=b, animals_tied=c, animal_sign_p=q,
                        supported=gain["net"] > 0 and win > lose and p <= .05)
    return dict(sets=len(hits), draws_per_animal=hits.shape[-1], **total,
                by_set=by_set, by_animal=by_animal)
