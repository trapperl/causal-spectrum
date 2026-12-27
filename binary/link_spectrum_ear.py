"""Paired-action stereo memory. All model operations are integer.

Calibration labels are (heard - quiet) changes in shoulder and relative
elbow displacement per sample window, in ticks of 2**-20 of a turn.
No simulator, spectral bands, microphone geometry or source labels.
"""
from math import isqrt

import numpy as np

from effect_rows import EffectTable, contrast


MAX_LAG = 32
DEPTH = 6


def _packets(samples):
    x = np.asarray(samples)
    if x.ndim != 3 or x.shape[1:] != (2, 160) or x.dtype != np.int8:
        raise ValueError('expected (batch, 2, 160) signed 8 bit PCM')
    return x.astype(np.int64)


def _questions(x, energy):
    """Signed short-lag agreements at every supplied offset, unitless."""
    left, right = x[:, 0], x[:, 1]
    def dot(a, b):
        return (a*b).sum(axis=1)
    # Each product sum is bounded by 320 * 128**2. Scale before dividing.
    def scaled(values):
        return (values * 65536) // np.maximum(1, energy)
    values = [scaled(dot(left, left) - dot(right, right)), scaled(dot(left, right))]
    for d in range(1, MAX_LAG + 1):
        values.extend([scaled(dot(x[:, :, d:].reshape(len(x), -1),
                                  x[:, :, :-d].reshape(len(x), -1))),
                       scaled(dot(left[:, d:], right[:, :-d])),
                       scaled(dot(right[:, d:], left[:, :-d]))])
    return np.stack(values, axis=1)


def _directions(delta):
    # A supplied coarse direction family. No physical event names are given.
    norm = np.maximum(1, np.max(abs(delta), axis=1, keepdims=True))
    code = np.sign(delta) * ((4*abs(delta) + norm//2) // norm)
    return np.unique(code, axis=0, return_inverse=True)[1].ravel()


def _candidates(x, labels):
    """For each question select the cut minimizing within-side disagreement.

    D(S) counts ordered pairs with different measured direction. Compare
    D(L)/|L| + D(R)/|R| by integer cross-products. Exclude constant questions.
    """
    n = len(labels)
    total = np.bincount(labels)
    for i, column in enumerate(x.T):
        order = np.argsort(column, kind='stable')
        a, y = column[order], labels[order]
        cuts = np.flatnonzero(a[:-1] != a[1:])
        if len(cuts) == 0:
            continue
        left = cuts + 1
        right = n - left
        dl, dr = left * left, right * right
        for k in np.flatnonzero(total):
            count = np.cumsum(y == k, dtype=np.int64)[cuts]
            dl -= count * count
            dr -= (total[k] - count)**2
        numer = dl * right + dr * left
        denom = left * right
        # Up to 16,384 training examples. The final cross products need
        # Python integers even though each numerator and denominator fits i64.
        num, den, cut = 0, 1, None
        for p, q, j in zip(numer.tolist(), denom.tolist(), cuts.tolist()):
            if cut is None or p*den < num*q:
                num, den, cut = p, q, j
        threshold = int(a[cut] + a[cut+1]) // 2
        # Align answer polarity on one training record, kept fixed at inference.
        yield (i, threshold, int(column[0] > threshold)), num, den


def _ask(x, query):
    i, threshold, flip = query
    return (x[:, i] > threshold) ^ bool(flip)


def _split(x, labels):
    """An answer may replace another only on the empirical direction rows."""
    candidates = []
    p, q = 0, 1
    for question, a, b in _candidates(x, labels):
        if not candidates or a*q < p*b:
            p, q, candidates = a, b, []
        if a*q == p*b:
            candidates.append(question)
    if not candidates:
        return None
    table = EffectTable((0, 1))
    for question in candidates:
        answer = _ask(x, question)
        for side in (0, 1):
            counts = np.bincount(labels[answer == side])
            for index in np.flatnonzero(counts):
                table.add(question, side, int(index), int(counts[index]))
    table.freeze()
    rep = candidates[0]
    law = table.label(rep)
    questions = tuple(c for c in candidates if table.label(c) == law)
    # A nonzero observed contrast is required to split.
    gap = contrast(table.row(rep, 0), table.row(rep, 1))
    if not gap[0]:
        return None
    return questions, dict(table.audit(), selected=len(questions),
                           representative=rep, contrast=gap)


def _vote(x, questions):
    votes = sum((_ask(x, q).astype(np.int64) for q in questions))
    return np.where(2 * votes == len(questions), _ask(x, questions[0]),
                    2 * votes > len(questions))


def _build(x, amp, delta, labels, depth, log):
    if depth and len(np.unique(labels)) > 1:
        split = _split(x, labels)
        if split:
            questions, evidence = split
            high = _vote(x, questions)
            if high.any() and not high.all():
                log.append(evidence)
                return (questions, *(_build(x[mask], amp[mask], delta[mask],
                                             labels[mask], depth-1, log)
                                     for mask in (~high, high)))
    # Empirical change per unit of measured packet amplitude. Contradictory
    # direction labels at an unresolved leaf cause abstention.
    if len(np.unique(labels)) > 1:
        return None, np.zeros(2, dtype=np.int64), 1
    return None, delta.sum(axis=0), max(1, int(amp.sum()))


def _read(node, x, amp, representative):
    questions, a, b = node
    if questions is None:
        return (amp[:, None] * a + b//2) // b
    high = _ask(x, questions[0]) if representative else _vote(x, questions)
    out = np.empty((len(x), 2), dtype=np.int64)
    for mask, child in ((~high, a), (high, b)):
        if mask.any():
            out[mask] = _read(child, x[mask], amp[mask], representative)
    return out


def _amplitude(energy, floor):
    return np.array([isqrt(max(0, int(v)-floor)) for v in energy], dtype=np.int64)


class Ear:
    def __init__(self, root, gate, floor, log):
        self.root, self.gate, self.floor, self.log = root, gate, floor, log

    def predict(self, samples, *, representative=False):
        x = _packets(samples)
        energy = (x*x).sum(axis=(1, 2))
        active = energy > self.gate
        out = np.zeros((len(x), 2), dtype=np.int64)
        if active.any():
            e = energy[active]
            out[active] = _read(self.root, _questions(x[active], e),
                                _amplitude(e, self.floor), representative)
        return out

    def audit(self):
        return dict(energy_gate=self.gate, noise_floor=self.floor, splits=self.log,
                    merged=sum(row['merged'] for row in self.log))


def fit(samples, delta):
    """Fit on paired trials including inactive noise and zero-effect decoys."""
    x, raw = _packets(samples), np.asarray(delta)
    if (not 0 < len(x) <= 16384 or raw.shape != (len(x), 2) or
            raw.dtype.kind != 'i' or np.any(raw < -(1 << 20)) or np.any(raw > (1 << 20))):
        raise ValueError('expected signed two-axis changes of at most one turn')
    raw = raw.astype(np.int64)
    energy = (x*x).sum(axis=(1, 2))
    effect = np.any(raw != 0, axis=1)
    if not effect.any():
        return Ear(None, 320*128*128, 0, [])
    edge = int(energy[effect].min())
    silent = energy[energy < edge]
    gate = (int(silent.max()) + edge) // 2 if len(silent) else 0
    floor = int(silent.sum()) // len(silent) if len(silent) else 0
    use = energy > gate
    if not use.any():
        raise ValueError('no observable audio for the supplied changes')
    e = energy[use]
    log = []
    root = _build(_questions(x[use], e), _amplitude(e, floor), raw[use],
                  _directions(raw[use]), DEPTH, log)
    return Ear(root, gate, floor, log)
