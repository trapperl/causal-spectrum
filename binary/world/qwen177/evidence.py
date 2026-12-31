"""Finite-prefix swap checks and teacher-forced full-vocabulary scores for 177."""
import math

import numpy as np


def _matrix(x, shape=None):
    if (not isinstance(x, np.ndarray) or x.ndim != 2 or not x.size or
            x.dtype.kind != "f" or (shape is not None and x.shape != shape)):
        raise ValueError("expected matching nonempty floating logit matrices")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite forecast")


def _chunks(n):
    for start in range(0, n, 8):
        yield slice(start, start + 8)


def _center(x, top):
    # Log odds against the SAME full-model winner, even if x changes winner.
    y = x.astype(np.float64)
    y -= y[np.arange(len(y)), top, None]
    return y


class Noise:
    """Freeze a separate log-odds envelope at every prefix.

    The first eight equivalent full-model layouts supply independent reference
    maxima. Look at the next eight cumulatively at 1, 2, 4 and 8. On the first
    look covering the reference in every coordinate, capping by that reference
    leaves exactly its envelope. An uncovered prefix requires exact equality.
    """

    def __init__(self, base, repeats):
        _matrix(base)
        self._top = base.argmax(axis=1)
        self._base = np.empty(base.shape, dtype=np.float64)
        for s in _chunks(len(base)):
            self._base[s] = _center(base[s], self._top[s])
        self._limit = np.zeros_like(self._base)
        observed = np.zeros_like(self._base)
        first = np.zeros(len(base), dtype=np.int8)
        unstable = np.zeros(len(base), dtype=bool)
        looks = (1, 2, 4, 8)
        layouts = iter(repeats)
        for i in range(1, 17):
            try:
                x = next(layouts)
            except StopIteration as exc:
                raise ValueError("expected sixteen noise layouts") from exc
            _matrix(x, base.shape)
            unstable |= x.argmax(axis=1) != self._top
            peak = self._limit if i <= 8 else observed
            for s in _chunks(len(base)):
                np.maximum(peak[s], self._delta(x, s), out=peak[s])
                if i - 8 in looks:
                    covered = (observed[s] >= self._limit[s]).all(axis=1)
                    np.copyto(first[s], i - 8, where=covered & (first[s] == 0))
            del x
        if any(True for _ in layouts):
            raise ValueError("expected sixteen noise layouts")
        self._limit[first == 0] = 0
        self._counts = {str(k): int((first == k).sum()) for k in looks}
        self._unstable = int(unstable.sum())

    def _delta(self, x, s):
        y = _center(x[s], self._top[s])
        y -= self._base[s]
        return np.abs(y, out=y)

    def fail(self, candidate):
        """True for every prefix with a changed winner or any excess drift."""
        _matrix(candidate, self._base.shape)
        broken = candidate.argmax(axis=1) != self._top
        for s in _chunks(len(candidate)):
            broken[s] |= (self._delta(candidate, s) > self._limit[s]).any(axis=1)
        return broken

    def summary(self):
        return {
            "prefixes": len(self._top),
            "looks": dict(self._counts),
            "abstentions": len(self._top) - sum(self._counts.values()),
            "layout_top1_unstable_prefixes": self._unstable,
            "nonzero_allowances": int(np.count_nonzero(self._limit)),
            "mean_allowance_nats": float(self._limit.mean()),
            "max_allowance_nats": float(self._limit.max()),
        }


def _log_probs(x):
    y = x.astype(np.float64)
    y -= y.max(axis=1, keepdims=True)
    y -= np.log(np.exp(y).sum(axis=1, keepdims=True))
    return y


def scores(base, candidate, targets):
    """KL(full || candidate) in nats and perplexities on the same targets."""
    _matrix(base)
    _matrix(candidate, base.shape)
    n, vocab = base.shape
    labels = np.asarray(targets)
    if (labels.shape != (n,) or labels.dtype.kind not in "iu" or
            labels.min() < 0 or labels.max() >= vocab):
        raise ValueError("expected one in-vocabulary target per prefix")
    changes = int((base.argmax(axis=1) != candidate.argmax(axis=1)).sum())
    kl, nll_p, nll_q = np.empty((3, n), dtype=np.float64)
    for s in _chunks(n):
        p = _log_probs(base[s])
        q = _log_probs(candidate[s])
        rows = np.arange(len(p))
        nll_p[s] = -p[rows, labels[s]]
        nll_q[s] = -q[rows, labels[s]]
        # Roundoff can put a near-zero KL just below zero. This statistic
        # plays no part in admission.
        kl[s] = np.maximum(0, (np.exp(p) * (p - q)).sum(axis=1))
    return {
        "prefixes": n,
        "kl_mean_nats": float(kl.mean()),
        "kl_max_nats": float(kl.max()),
        "top1_agreement": (n - changes) / n,
        "top1_changes": changes,
        "base_ppl": math.exp(float(nll_p.mean())),
        "ppl": math.exp(float(nll_q.mean())),
    }
