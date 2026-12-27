"""Audit next-sensor and later-exit forecasts on disjoint paired histories.

The caller supplies separate practice and held-out starts. Each offset gets
its own models. Both actions see the same prefix, including after shuffling
the audio. A missing next sample is never scored as a black, silent image.
"""

from collections import Counter
from random import Random

from binary.consequence145 import Consequences


def conditional(y):
    """Estimate E[sensor | live] from zero-filled observations and a live byte.

    The raw means include zeros for unavailable readings. Round once after
    division and clamp to the byte range. An impossible live prediction has
    no conditional estimate and uses zeros as the fallback.
    """
    live = y[40]
    if not live:
        return (0,)*40
    return tuple(min(255, (q*255 + live//2)//live) for q in y[:40])


def _pairs(rows):
    if len(rows) % 2:
        raise ValueError("Expected complete pairs")
    pairs = []
    for i in range(0, len(rows), 2):
        (x, a, y), (other, b, z) = rows[i:i+2]
        if len(x) != 120 or tuple(x) != tuple(other) or (a, b) != (0, 1):
            raise ValueError("Expected keep and change at one shared history")
        for target in (y, z):
            if (len(target) != 43 or any(v not in (0, 255) for v in target[40:])
                    or (not target[40] and any(target[:40])) or target[41] > target[42]):
                raise ValueError("Invalid sensor or exit target")
        pairs.append((tuple(x), (tuple(y), tuple(z))))
    return pairs


def _visual(x):
    return x[:35] + x[40:75] + x[80:115]


def _swap(x, other):
    return tuple(v if j % 40 < 35 else other[j] for j, v in enumerate(x))


def _totals():
    return dict(rows=0, pairs=0, visual_abs=0, visual_n=0, sound_abs=0, sound_n=0,
                exit538_sq=0, exit634_sq=0, exit_n=0, live_sq=0, effect_abs=0,
                effect_n=0, zero_effect_abs=0)


def _add(t, predicted, observed):
    t["pairs"] += 1
    sensors = tuple(conditional(pred) for pred in predicted)
    for guess, reading, y in zip(predicted, sensors, observed, strict=True):
        t["rows"] += 1
        # Divide the following three integer sums by exit_n to obtain
        # mean squared probability errors on the unit interval.
        t["exit_n"] += 255**2
        t["live_sq"] += (guess[40]-y[40])**2
        t["exit538_sq"] += (guess[41]-y[41])**2
        t["exit634_sq"] += (guess[42]-y[42])**2
        if y[40]:
            t["visual_abs"] += sum(abs(reading[j]-y[j]) for j in range(35))
            t["visual_n"] += 35
            t["sound_abs"] += sum(abs(reading[j]-y[j]) for j in range(35, 40))
            t["sound_n"] += 5
    # Compare signed changes in bytes with the prediction that the command
    # makes no difference. Require an observed sample under both commands.
    if observed[0][40] and observed[1][40]:
        for j in range(40):
            truth = observed[1][j]-observed[0][j]
            effect = sensors[1][j]-sensors[0][j]
            t["effect_abs"] += abs(effect-truth)
            t["zero_effect_abs"] += abs(truth)
            t["effect_n"] += 1


def score(training, evaluation):
    """Return compact integer numerators, denominators and memory counts."""
    modes = {name: _totals() for name in ("both", "visual", "shuffled", "marginal")}
    memory = Counter()
    slots = skipped = training_pairs = shuffle_skipped = 0
    for at in sorted(set(training) | set(evaluation)):
        if not training.get(at) or not evaluation.get(at):
            skipped += 1
            continue
        train, test = _pairs(training[at]), _pairs(evaluation[at])
        slots += 1
        training_pairs += len(train)
        full = Consequences.fit((x, a, y) for x, ys in train for a, y in enumerate(ys))
        vision = Consequences.fit((_visual(x), a, y)
                                  for x, ys in train for a, y in enumerate(ys))
        memory.update(full.stats())
        marginal = tuple(full.marginal(a) for a in (0, 1))
        # A cyclic permutation of a shuffled order deranges the pair indices.
        order = list(range(len(test)))
        Random(14582000+at).shuffle(order)
        donor = dict(zip(order, order[1:]+order[:1], strict=True))
        for i, (x, observed) in enumerate(test):
            _add(modes["marginal"], marginal, observed)
            queries = [(full, "both", x), (vision, "visual", _visual(x))]
            if len(test) > 1:
                queries.append((full, "shuffled", _swap(x, test[donor[i]][0])))
            else:
                shuffle_skipped += 1
            for model, mode, history in queries:
                predictions = tuple(model.predict(history, a) for a in (0, 1))
                _add(modes[mode], predictions, observed)
    return dict(slots=slots, skipped_slots=skipped, training_pairs=training_pairs,
                shuffle_skipped_pairs=shuffle_skipped, memory=dict(memory), modes=modes)
