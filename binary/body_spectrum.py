"""Single-link control by separating and reusing matched intervention rows.

No renderer, simulator, old learned dynamics, state labels or package for
optimization are available to the controller. Grid, periodic differences,
goal, actions, discount, interpolation and search budget are supplied.
"""
import numpy as np

from effect_rows import EffectTable

TURN, HALF, DP, DV, LIMIT = 4096, 2048, 16, 8, 512
N, M = TURN // DP, 2 * LIMIT // DV + 1
ACTIONS = (-1, 0, 1)
MENU = np.array(ACTIONS, dtype=np.int64)
STATES = N * M


def wrap(x):
    return (x + HALF) % TURN - HALF


def grid():
    return (np.repeat(np.arange(N, dtype=np.int64) * DP, M),
            np.tile(np.arange(-LIMIT, LIMIT+1, DV, dtype=np.int64), N))


def _matrix(x, shape):
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind not in 'iu' or np.any(x >= HALF) or np.any(x < -HALF):
        raise ValueError('expected measured signed changes in ticks')
    return x.astype(np.int64)


def train(reference, partial, query):
    """Match complete response laws to partial interventions on alternate poses.

    No access to the withheld third response except by explicitly requesting a
    new measurement when no unique continuation is supported. A unique empirical
    continuation is a testable prediction, not a proof for a new reset.
    """
    ref = np.flatnonzero((np.arange(STATES) // M) % 2 == 0)
    target = np.flatnonzero((np.arange(STATES) // M) % 2 == 1)
    source = _matrix(reference, (len(ref), 3))
    known = _matrix(partial, (len(target), 2))
    book = EffectTable(ACTIONS)
    for h, row in zip(ref.tolist(), source.tolist()):
        for a, y in zip(ACTIONS, row):
            book.add(h, a, y)
    book.freeze()
    rules = {}
    for h in book.representatives():
        effect = tuple(book.row(h, a)[0][0] for a in ACTIONS)
        rules.setdefault(effect[:2], set()).add(effect[2])
    values = np.empty((STATES, 3), dtype=np.int64)
    values[ref] = source
    values[target, :2] = known
    missing, inferred = [], []
    for h, row in zip(target.tolist(), known.tolist()):
        candidates = rules.get(tuple(row), ())
        if len(candidates) == 1:
            values[h, 2] = next(iter(candidates))
            inferred.append(h)
        else:
            missing.append(h)
    if missing:
        values[missing, 2] = _matrix(query(tuple(missing)), (len(missing),))
    # The predicted row must retain its provenance even if it equals a measured one.
    stats = dict(reference=book.audit(), queried=len(missing), inferred=len(inferred),
                 measured=STATES*3-len(inferred),
                 most_separating=book.distinguish(book.representatives()))
    return values, np.array(inferred, dtype=np.int64), stats


def _indices(p, v):
    # Coordinates are always signed int64. Clamp lookup, never wrap velocity.
    x = p % TURN
    y = np.clip(v + LIMIT, 0, 2*LIMIT-1)
    i = x // DP * M + y // DV
    j = (i + M) % STATES
    return i, j, x % DP, y % DV


def _blend(a, b, c, d, r, t):
    return (DP-r)*((DV-t)*a + t*b) + r*((DV-t)*c + t*d)


class Dynamics:
    """Only effect rows share storage. Absolute pose and speed remain distinct."""
    def __init__(self, changes, shared=True):
        raw = _matrix(changes, (STATES, 3))
        if shared:
            self.classes, self.ids = np.unique(raw, axis=0, return_inverse=True)
            self.ids = self.ids.ravel()
        else:
            self.classes, self.ids = raw, np.arange(STATES)
        if not np.array_equal(self.classes[self.ids], raw):
            raise AssertionError('lost an action distinction')

    def predict(self, p, v, a):
        i, j, r, t = _indices(p, v)
        def delta(k):
            return self.classes[self.ids[k], a+1]
        change = _blend(delta(i), delta(i+1), delta(j), delta(j+1), r, t)
        speed = v + (change + DP*DV//2) // (DP*DV)
        return (p + speed) % TURN, speed

    def terms(self, p, v):
        p, v = self.predict(p[..., None], v[..., None], MENU)
        cost = np.minimum(1024, (wrap(p)**2 + 6*v*v)//64) + 3*abs(MENU)
        return (*_indices(p, v), cost)

    @staticmethod
    def evaluate(values, terms):
        i, j, r, t, cost = terms
        later = _blend(values[i], values[i+1], values[j], values[j+1], r, t)
        return cost + (63*later + 4096)//8192

    def plan(self):
        # Same supplied task costs, discount and sweep budget as the old lab.
        # Values are bounded by 120*1027. Weighted backups fit signed 64 bits.
        terms = self.terms(*grid())
        self.values = np.zeros(STATES, dtype=np.int64)
        for _ in range(120):
            self.values = self.evaluate(self.values, terms).min(axis=1)
        return self

    def choose(self, p, v):
        return self.evaluate(self.values, self.terms(p, v)).argmin(axis=-1)-1


class Controller:
    """One update per tick. Only incoming images, timed audio and memory."""
    def __init__(self, eye, ear, dynamics):
        self.eye, self.ear, self.dynamics = eye, ear, dynamics
        self.last = self.forecast = None

    def act(self, pictures, knocks=None, *, passive=False, collapse=False):
        if pictures is None:
            if self.forecast is None:
                raise ValueError('first tick requires an image')
            p, v = self.forecast
            self.last = None
        else:
            p = np.array([self.eye.observe(image) for image in pictures], dtype=np.int64)
            if self.forecast is None:
                v = np.zeros_like(p)
            elif self.last is None:
                v = self.forecast[1]
            else:
                v = wrap(p-self.last)
            self.last = p
        if knocks is not None:
            v = v + np.array([self.ear.hear(wave, collapse=collapse) for wave in knocks],
                             dtype=np.int64)
        action = self.dynamics.choose(p, v)
        if passive:
            action.fill(0)
        self.forecast = self.dynamics.predict(p, v, action)
        return action
