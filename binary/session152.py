"""Private, single-use 152 deck. Only the two human-rated methods can appear."""

from collections import Counter
from pathlib import Path
from secrets import SystemRandom

import numpy as np

from binary import session151, stats152
from binary.stats152 import ANIMALS, PER_ANIMAL, TOTAL


ATTEMPTS = 80


def plan(attempts, rng=None):
    """Choose distinct attempt indices privately before seeing any final drafts."""
    if type(attempts) is not int or attempts < sum(PER_ANIMAL.values()):
        raise ValueError("insufficient attempts per animal")
    rng = SystemRandom() if rng is None else rng
    key = []
    for y in range(len(ANIMALS)):
        order = list(range(attempts))
        rng.shuffle(order)
        start = 0
        for source, count in PER_ANIMAL.items():
            key.extend(dict(source=source, animal=y, index=i) for i in order[start:start+count])
            start += count
    rng.shuffle(key)
    return key


def _check(cards):
    counts, seen = Counter(), set()
    for row in cards:
        source, animal, i = row["source"], row["animal"], row["index"]
        if (type(source) is not str or source not in PER_ANIMAL
                or type(animal) is not int or not 0 <= animal < len(ANIMALS)
                or type(i) is not int or not 0 <= i < ATTEMPTS or (animal, i) in seen):
            raise ValueError("invalid or repeated attempt")
        seen.add((animal, i))
        counts[animal, source] += 1
    if any(counts[y, source] != n for source, n in PER_ANIMAL.items() for y in range(len(ANIMALS))):
        raise ValueError("wrong card mix")


def create(folder, key, drafts, repaired, features, metadata):
    """Use untouched drafts and the second surrounding pass, never a matched twin."""
    _check(key)
    if (drafts.shape != (len(ANIMALS), ATTEMPTS, 28, 28)
            or repaired.shape != (2, 2, *drafts.shape)):
        raise ValueError("expected complete 152 batches")
    sources = dict(draft=drafts, surrounding=repaired[0, 1])
    session151.write_session(folder, key, sources, features, metadata, TOTAL)


def _audit(features):
    from binary.audit152 import report
    return report(features)


def score(folder):
    """Join owner answers and machine predictions only after the durable lock."""
    key, answers = session151.read_locked(folder, TOTAL)
    _check(key["cards"])
    automatic, predictions, flags = _audit(key["features"])
    for source in PER_ANIMAL:
        labels = np.asarray(predictions[source])
        near = np.asarray(flags[source])
        if (labels.shape != (len(ANIMALS), ATTEMPTS) or labels.dtype.kind not in "iu"
                or np.any((labels < -1) | (labels >= len(ANIMALS)))
                or near.shape != labels.shape or near.dtype.kind != "b"):
            raise ValueError("invalid audit output")
    joined = []
    for row in key["cards"]:
        src, y, i = row["source"], row["animal"], row["index"]
        joined.append(dict(source=src, animal=y, judge=int(predictions[src][y][i]),
                           near=bool(flags[src][y][i])))
    result = dict(preparation=key["preparation"], rating=stats152.summarize(joined, answers),
                  automatic=automatic)
    session151._save(Path(folder)/"summary.json", result)
    return result


class Session(session151.Session):
    total = TOTAL
    scorer = staticmethod(score)
