"""Forecast comparisons against the original BF16 model on fixed histories.

One gate per tape. Total variation is the largest change in probability of
any event in the next-token vocabulary. The tolerance at a site is the worst
movement of that site's original forecast across 16 equivalent layouts.
This is an empirical comparison, not a guarantee about unseen histories.
"""
import numpy as np

from ..qwen177.evidence import _center, _chunks, _log_probs, _matrix, scores

LAYOUTS = 16


def _distances(base, other, top, calibrating):
    """All coordinates and both distributions, in FP64 on one small slice."""
    delta = _center(other, top)
    delta -= _center(base, top)
    np.abs(delta, out=delta)
    p, q = _log_probs(base), _log_probs(other)
    prob = np.exp(p)
    kl = np.maximum(0, (prob * (p - q)).sum(axis=1)) if calibrating else None
    prob -= np.exp(q)
    tv = .5 * np.abs(prob, out=prob).sum(axis=1)
    return delta, tv, kl


class Gate:
    """Keep per-site limits private. No pooling of layout noise across sites."""

    def __init__(self, base, repeats):
        _matrix(base)
        self._base = base.copy()
        n = len(base)
        self._winners = np.empty((LAYOUTS + 1, n), dtype=np.int64)
        top = self._winners[0]
        top[:] = base.argmax(axis=1)
        self._coord = np.zeros(base.shape, dtype=np.float64)
        self._tv = np.zeros(n, dtype=np.float64)
        layout_kl = np.empty((LAYOUTS, n), dtype=np.float64)
        layouts = iter(repeats)
        for i in range(LAYOUTS):
            try:
                x = next(layouts)
            except StopIteration as exc:
                raise ValueError("expected sixteen reference layouts") from exc
            _matrix(x, self._base.shape)
            self._winners[i + 1] = x.argmax(axis=1)
            for s in _chunks(n):
                delta, tv, kl = _distances(self._base[s], x[s], top[s], True)
                np.maximum(self._coord[s], delta, out=self._coord[s])
                np.maximum(self._tv[s], tv, out=self._tv[s])
                layout_kl[i, s] = kl
            del x
        if any(True for _ in layouts):
            raise ValueError("expected sixteen reference layouts")
        flips = self._winners[1:] != top
        self._summary = dict(
            prefixes=n, layouts=LAYOUTS,
            layout_top1_unstable_prefixes=int(flips.any(axis=0).sum()),
            layout_top1_agreement=float((~flips).mean()),
            layout_kl_mean_nats=float(layout_kl.mean()),
            layout_kl_max_nats=float(layout_kl.max()),
            tv_limit_mean=float(self._tv.mean()), tv_limit_max=float(self._tv.max()),
            tv_zero_limits=int((self._tv == 0).sum()),
        )

    def summary(self):
        return self._summary.copy()

    def audit(self, logits, targets):
        """Return aggregate diagnostics and a private bool mask of TV vetoes.

        The coordinate and TV tests each require a winner actually observed at
        that prefix. The centered-logit equality and coordinate veto counts
        are diagnostics only. The main veto uses the entire probability mass.
        """
        stats = scores(self._base, logits, targets)
        unseen = (self._winners != logits.argmax(axis=1)).all(axis=0)
        coord = unseen.copy()
        tv = np.empty(len(logits), dtype=np.float64)
        unequal = np.empty(len(logits), dtype=bool)
        for s in _chunks(len(logits)):
            delta, tv[s], _ = _distances(self._base[s], logits[s], self._winners[0, s], False)
            unequal[s] = (delta != 0).any(axis=1)
            coord[s] |= (delta > self._coord[s]).any(axis=1)
        veto = unseen | (tv > self._tv)
        stats.update(tv_mean=float(tv.mean()), tv_max=float(tv.max()),
                     exact_logodds_vetoes=int(unequal.sum()), coord_vetoes=int(coord.sum()),
                     tv_vetoes=int(veto.sum()), unseen_winners=int(unseen.sum()),
                     max_excess_tv=float(np.maximum(0., tv-self._tv).max()))
        return stats, veto
