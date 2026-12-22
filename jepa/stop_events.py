"""Sequential assignment of new events to previously discovered groups."""
import numpy as np

from .count_groups import distances
from .count_metrics import _counts
from .discovery import hidden

CHECKS = (1, 2, 4, 8)
FIXED = {1: 'one', 4: 'four', 8: 'eight'}


def event_choice(model, mean_features):
    """Return nearest centers and the events safely inside a center's radius."""
    z = (np.asarray(mean_features, dtype=np.float64) - model.mean) @ model.basis
    d2 = distances(z, model.centers)
    winner = d2.argmin(axis=1)
    if model.count < 2:
        return winner, np.zeros(len(winner), dtype=bool)
    centers2 = distances(model.centers, model.centers)
    np.fill_diagonal(centers2, np.inf)
    separation2 = centers2.min(axis=1)[winner]
    # Distances are squared. The acceptance radius is one third of the
    # distance from the winning center to its nearest distinct competitor.
    accept = (separation2 > 0) & (9 * d2.min(axis=1) <= separation2)
    return winner, accept


def run_events(model, training_x, truth_train, teacher, rest, clean, truth, sigma, rng):
    """Compare first acceptance with forced decisions on the same view stream.

    The simulation generates all eight views for the fixed policies. Once an
    adaptive decision is made it cannot change. Unresolved events pay for all
    eight views. Training and test labels are used only after decisions freeze.
    """
    base = hidden(teacher, rest)
    total = np.zeros_like(base, dtype=np.float64)
    n = len(base)
    chosen = np.full(n, -1, dtype=int)
    spent = np.full(n, CHECKS[-1], dtype=int)
    fixed, stops = {}, {}
    for t in range(1, CHECKS[-1] + 1):
        noise = rng.standard_normal(clean.shape)
        frame = rest + (clean + sigma * noise).astype(np.float32)
        total += hidden(teacher, frame) - base
        if t not in CHECKS:
            continue
        winner, accept = event_choice(model, total / t)
        first = accept & (chosen < 0)
        chosen[first] = winner[first]
        spent[first] = t
        stops[str(t)] = int(first.sum())
        if t in FIXED:
            fixed[t] = winner

    groups, labels, counts = _counts(truth_train, model.predict(training_x))
    mapping = dict(zip(groups, labels[counts.argmax(axis=1)]))

    def result(pred, views):
        abstain = int((pred < 0).sum())
        correct = int(sum(g in mapping and mapping[g] == y for g, y in zip(pred, truth)))
        return dict(n=n, correct=correct, wrong=n-correct-abstain, abstain=abstain,
                    views=int(views))

    scores = {'adaptive': dict(**result(chosen, spent.sum()), stops=stops)}
    for t, pred in fixed.items():
        scores[FIXED[t]] = result(pred, n*t)
    return scores
