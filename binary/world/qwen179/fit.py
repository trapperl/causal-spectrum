"""A signed index, shared-context walk and residual read repair for each cut."""
import numpy as np

from ..qwen177.search import _array
from ..qwen177.structure import take
from ..qwen178.fold import ANCHORS, RIDGE, projector, representatives
from .profiles import exact_pairs, signed_groups
from .span import Span


class Walk:
    """Apply u W to all channels without constructing a square channel matrix."""

    def __init__(self, x, energy):
        # Columns here are rows of M in the paper.
        self.m = np.concatenate((np.maximum(x, 0), np.maximum(-x, 0)), dtype=np.float64)
        self.energy = energy
        self.site = self.m.sum(1, dtype=np.float64)
        self.mass = self.m.sum(0, dtype=np.float64)
        self.site[self.site == 0] = 1.
        self.unit = np.sqrt(energy.astype(np.float64)) / np.where(self.mass, self.mass, 1.)

    def choose(self, donors, available, count):
        # Walk from the remaining donors in both orientations. Flipping the
        # visiting profile does not change the original context frequencies.
        u = np.zeros(len(self.mass))
        u[donors] = self.unit[donors]
        profile = self.m @ u
        flipped = np.roll(profile, len(profile)//2)
        incoming = (np.stack([profile, flipped]) / self.site) @ self.m
        mass = incoming.max(0)[available]
        priority = np.lexsort((available, -self.energy[available], -mass))
        return available[priority[:count]]


def _signal(x, w, ids):
    """Lost read on discovery rows. The output weights stay on their device."""
    if not len(ids):
        return np.zeros((len(x), w.shape[0]), np.float32)
    cols = take(w, 1, ids)
    if isinstance(cols, np.ndarray):
        return x[:, ids] @ cols.astype(np.float32, copy=False).T
    import torch
    return _array(torch.as_tensor(x[:, ids], device=w.device) @ cols.float().T)


class Scores:
    """Rank all available survivors by ||x_j.T R||² / ||x_j||²."""

    def __init__(self, x, weight):
        lengths = np.linalg.norm(x.astype(np.float64), axis=0)
        self.active = lengths > 0
        unit = (x / np.where(self.active, lengths, 1.)).T
        self.cpu = isinstance(weight, np.ndarray)
        if self.cpu:
            self.unit = unit
        else:
            import torch
            self.unit = torch.as_tensor(unit.astype(np.float32), device=weight.device)

    def __call__(self, residual):
        if self.cpu:
            # In CPU fixtures use whichever product has fewer columns.
            if residual.shape[1] <= residual.shape[0]:
                return np.sum((self.unit @ residual)**2, axis=1)
            return np.sum((self.unit @ (residual @ residual.T)) * self.unit, axis=1)
        import torch
        r = torch.as_tensor(residual, device=self.unit.device, dtype=torch.float32)
        # Block the candidates so a 25,600 x 5,120 score workspace is never needed.
        values = [(block @ r).square_().sum(1) for block in self.unit.split(2048)]
        return _array(torch.cat(values))


def _select(x, energy, walk, score, remaining, survivors, exact, target, count, ridge):
    """Keep exact partners, then use half of the open slots for W proposals.

    Refit the still missing signal jointly after each batch of up to eight
    additional columns. Every nonzero survivor competes at each such step.
    """
    ids = exact
    if not len(remaining) or not np.any(target):
        return ids, None
    available = np.zeros_like(score.active)
    available[survivors] = score.active[survivors]
    available[ids] = False
    slots = min(int(available.sum()), max(count - len(ids), 0))
    if slots:
        # With one free slot let all survivors compete by residual decrease.
        first = walk.choose(remaining, np.flatnonzero(available), slots//2)
        available[first] = False
        ids = np.concatenate((ids, first))
        slots -= len(first)
    while True:
        if len(ids):
            # Even if the exact lookup found many additional partners,
            # bound the regression to the fixed number of columns.
            basis = ids[:count]
            delta = projector(x, basis, ridge) @ target
            residual = target - x[:, basis] @ delta
        else:
            delta, residual = None, target
        if not slots:
            return ids, delta
        candidates = np.flatnonzero(available)
        values = score(residual)[candidates]
        if not np.isfinite(values).all():
            raise FloatingPointError("invalid residual energy")
        ranked = np.lexsort((candidates, -energy[candidates], -values))
        batch = candidates[ranked[:min(8, slots)]]
        ids = np.concatenate((ids, batch))
        available[batch] = False
        slots -= len(batch)


def _repair(x, weight, energy, groups, walk, score, order, cut, count, ridge):
    donors, survivors = order[:cut], order[cut:]
    matched, dest, ratio = exact_pairs(x, groups, donors, survivors, energy)
    exact, inverse = np.unique(dest, return_inverse=True)
    # Never discard an exact direction because the approximate dictionary
    # is full. An excess of exact groups uses additional read columns.
    needs = score.active.copy()
    needs[matched] = False
    remaining = donors[needs[donors]]
    signal = _signal(x, weight, remaining)
    target = _signal(x, weight, donors) if len(matched) else signal
    ids, delta = _select(x, energy, walk, score, remaining, survivors, exact,
                         signal, count, ridge)
    corrected = _array(take(weight, 1, ids)).T.astype(np.float64, copy=True)
    if len(matched):
        values = _array(take(weight, 1, matched)).T
        np.add.at(corrected, inverse, values * ratio[:, None])
    if delta is not None:
        corrected[:len(delta)] += delta
    read = np.ascontiguousarray(corrected.T, dtype=np.float32)
    if not np.isfinite(read).all():
        raise FloatingPointError("nonfinite folded read")
    stats = dict(exact_donors=len(matched), exact_partners=len(exact),
                 silent_donors=cut-len(matched)-len(remaining), anchors=len(ids))
    return ids, read, stats, target


def fit(x, weight, energy, order, cuts, count=ANCHORS, ridge=RIDGE, *, spans=True):
    """Return per-cut (anchors, corrected read) and aggregate discovery diagnostics."""
    x, order, energy = map(np.asarray, (x, order, energy))
    if (not len(cuts) or x.ndim != 2 or not x.size or x.dtype != np.float32
            or order.ndim != 1 or order.dtype.kind not in "iu" or energy.shape != order.shape
            or len(weight.shape) != 2 or weight.shape[1] != len(order) or not weight.shape[0]
            or x.shape[1] != len(order) or type(count) is not int or count < 1
            or ridge < 0 or not np.isfinite(ridge)
            or not np.isfinite(energy).all() or np.any(energy < 0)
            or not np.array_equal(np.sort(order), np.arange(len(order)))
            or any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 0 < k < len(order)
                   for k in cuts)):
        raise ValueError("invalid discovery matrix, order or cuts")
    groups = signed_groups(x)
    walk, score = Walk(x, energy), Scores(x, weight)
    if spans:
        # Only the diagnostic sees the historical, maximum-cut anchor pool.
        k = max(cuts)
        pinned = representatives(x, order[:k], order[k:], energy, count)
        span = Span(x, order, pinned)
    bank, summary = {}, {}
    for k in sorted(set(map(int, cuts)), reverse=True):
        ids, read, stats, target = _repair(x, weight, energy, groups, walk, score,
                                          order, k, count, ridge)
        if spans:
            stats.update(span.measure(k, ids, target))
        bank[k] = ids, read
        summary[str(k)] = stats
    return bank, summary
