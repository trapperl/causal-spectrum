"""Observation decisions and self-supervised calibration, independent of the simulator."""
from dataclasses import dataclass

import numpy as np

from .count_groups import discover, distances
from .count_metrics import _adjusted_rand, _counts

STAGES = (1, 2, 4, 8)
MIN_ARI = .90


def evidence(model, features):
    """A global spectral break and a local test of the least separated group."""
    if model.count < 2:
        return dict(gap=0., separation=0., strength=0.)
    spectrum = model.eigenvalues
    gap = float(spectrum[model.count-1] - spectrum[model.count])
    z = (features - model.mean) @ model.basis
    sq = distances(z, model.centers)
    ids = sq.argmin(axis=1)
    between = distances(model.centers, model.centers)
    np.fill_diagonal(between, np.inf)
    nearest = np.sqrt(between.min(axis=1))
    separation = 1.
    for j, spacing in enumerate(nearest):
        radii = np.sqrt(sq[ids == j, j])
        if len(radii) < 5 or spacing < 1.e-10:
            separation = 0.
            break
        fraction = float(np.quantile(radii, .9) / spacing)
        separation = min(separation, max(0., 1.-fraction))
    return dict(gap=gap, separation=separation, strength=min(gap, separation))


def agreement(a, b):
    """Adjusted Rand agreement of two unlabeled clusterings, up to permutation."""
    return float(_adjusted_rand(_counts(a, b)[2]))


def calibration_target(model, features, reference, reference_labels):
    ari = agreement(model.predict(features), reference_labels)
    ok = model.count >= 2 and model.count == reference.count and ari >= MIN_ARI
    return dict(reproduced=bool(ok), agreement=ari, **evidence(model, features))


def learn_threshold(rows):
    scores = np.asarray([r['strength'] for r in rows])
    positive = np.asarray([r['reproduced'] for r in rows], dtype=bool)
    if not np.isfinite(scores).all() or not positive.any() or positive.all():
        raise ValueError('Threshold learning needs finite scores of both classes')
    values = np.unique(np.r_[0., scores, 1.])
    candidates = (values[1:] + values[:-1]) / 2
    stop = scores[:, None] >= candidates
    fp = stop[~positive].mean(axis=0)
    fn = (~stop[positive]).mean(axis=0)
    cost = 2 * fp + fn
    i = np.flatnonzero(np.isclose(cost, cost.min(), atol=1.e-12, rtol=0.))[-1]
    return dict(threshold=float(candidates[i]), false_positive_rate=float(fp[i]),
                false_negative_rate=float(fn[i]), positives=int(positive.sum()),
                proposals=len(rows))


@dataclass
class Choice:
    views: int
    model: object
    features: np.ndarray
    report: dict

    @property
    def count(self):
        return self.model.count if self.report['accepted'] else None


def decide(features, views, threshold):
    if not 0 < threshold <= 1:
        raise ValueError('A positive threshold up to one is required')
    model = discover(features)
    report = evidence(model, features)
    report.update(views=views, proposed=model.count, accepted=bool(report['strength'] >= threshold))
    return Choice(views, model, features, report)


def observe(stream, threshold):
    """Consume a lazy stream of prefix means. Never request a view after acceptance."""
    history = []
    for expected in STAGES:
        views, features = next(stream)
        if views != expected:
            raise ValueError('Invalid observation order')
        choice = decide(features, views, threshold)
        history.append(choice.report)
        if choice.count is not None or views == STAGES[-1]:
            return choice, history
