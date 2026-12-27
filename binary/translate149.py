"""Experiment 149. Conditional transfer from spatially disjoint examples."""

import numpy as np

from binary import remote149, strokes146 as s


METHODS = ("local", "coarse", "exact")
DUMMY = np.zeros((2, s.CODES), np.int64)
PLACES = np.arange(784, dtype=np.int64)


def _ratio(a, b):
    """Positive integer ratio rounded half up, in 146 probability units."""
    return (s.SCALE*a + b//2)//b


def _mix(parent, prior):
    # Eligible codes cannot have any exact matches at the test position.
    # Thus the last level in 146 reduces to clipping the blended parent.
    return np.clip((parent+prior+1)//2, s.SCALE//500, s.SCALE-s.SCALE//500)


def _refinement(n, k, g, h):
    """Exact evidence with four observations at the full coarse rate."""
    return _ratio(k*(g+2)+4*(h+1), (n+4)*(g+2))


def _priors(remote):
    """Build transfer tables only on the common eligible support."""
    mask = remote.eligible
    n, k, g, h = (v[mask] for v in (remote.n, remote.k, remote.group_n, remote.group_k))
    if np.any((n <= 0) | (n >= g) | (k > n) | (h < k) | (h-k > g-n)):
        raise ValueError("inconsistent distant counts")
    p = np.zeros((5, 784, s.CODES), np.int64)
    p[0][mask] = _ratio(h+1, g+2)
    p[1][mask] = _refinement(n, k, g, h)
    p[2][mask] = _ratio(k+1, n+2)
    p[3][mask] = _ratio(n*h+g, (n+2)*g)
    p[4][mask] = s.SCALE//2
    return p


class Model:
    """The 146 position tables and a separate shared prior for distant evidence."""

    def __init__(self, train):
        self.train = np.asarray(train)
        self.remote = remote149.build(self.train)
        self.priors = _priors(self.remote)
        self.x = self.train.reshape(8, 784)
        self.code = s.contexts(self.train).reshape(8, 784)
        self.tables, _ = s._fit(self.x, self.code, DUMMY)
        top = self.tables[-1][0].reshape(784, s.CODES)
        if np.any(top > self.remote.near) or np.any(top[self.remote.eligible]):
            raise ValueError("local support leaked into a translated probe")

    def step(self, place, query):
        """Next probabilities on the three paths, each using its own prefix."""
        if query.ndim != 2 or query.shape[0] != 3:
            raise ValueError("expected three sets of causal contexts")
        p, n, k = s._local(self.tables, place, query)
        active = self.remote.eligible[place, query]
        result = s._finish(n, k, p)
        for i in (1, 2):
            prior = self.priors[i-1, place, query[i]]
            result[i] = np.where(active[i], _mix(p[i], prior), result[i])
        return result, active

    def forecast(self, codes):
        """Predict all held-out next dots before looking at their answers."""
        p, n, k = s._local(self.tables, PLACES, codes)
        eligible = self.remote.eligible[PLACES, codes]
        local = s._finish(n, k, p)
        ref = next(s._predict(self.x, self.code, codes, DUMMY))[1]
        if not np.array_equal(local, ref) or np.any(n[eligible]):
            raise ValueError("local reference mismatch")
        forecasts = {"local": local}
        for i, mode in enumerate(("coarse", "exact", "plain", "matched", "half")):
            prior = self.priors[i, PLACES, codes]
            forecasts[mode] = np.where(eligible, _mix(p, prior), local)
        return forecasts, eligible, self.remote.n[PLACES, codes], p

    def ablate(self, codes, truth, forecasts, eligible, parent):
        """Mean effect of omitting one exact observation, keeping coarse and local counts fixed.

        Average the two possible *losses* weighted by their actual multiplicities.
        With one original match the branch turns off. Larger groups retain it.
        """
        rows, places = np.nonzero(eligible)
        which = (places, codes[rows, places])
        n, k = self.remote.n[which], self.remote.k[which]
        g, h = self.remote.group_n[which], self.remote.group_k[which]
        y, base, exact = (v[eligible] for v in (truth, forecasts["local"], forecasts["exact"]))
        p = parent[eligible]
        if not np.array_equal(base, np.clip(p, s.SCALE//500, s.SCALE-s.SCALE//500)):
            raise ValueError("nonzero local evidence at exact level")
        if not np.array_equal(exact, _mix(p, _refinement(n, k, g, h))):
            raise ValueError("intact prior mismatch")

        def loss(pred):
            return -np.log2(np.where(y, pred, s.SCALE-pred)/s.SCALE)

        delta = np.zeros(len(y))
        movement = np.zeros(len(y))
        for removed, count in ((0, n-k), (1, k)):
            after = np.where(n == 1, base, _mix(p, _refinement(n-1, k-removed, g, h)))
            weight = count/n
            delta += weight*(loss(after)-loss(exact))
            movement += weight*np.abs(after-exact)/s.SCALE

        def stats(mask):
            m = int(mask.sum())
            return dict(dots=m, bits_lost=float(delta[mask].mean()) if m else None,
                        mean_absolute_shift=float(movement[mask].mean()) if m else None)

        return dict(all=stats(n > 0), gate_off=stats(n == 1), retained=stats(n > 1))
