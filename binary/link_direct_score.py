"""Integer action ranking from complete measured menus on a reset grid.

The fit is to scores, never to derivatives of the motion. All 41 physical
commands enter each row. The continuation assumes a quadratic score family
and a relaxed command lattice. Only the legal menu reaches the motor.
"""
from itertools import combinations, product

import numpy as np

from link_spectrum import HORIZON, MENU, TICK, error, wrap

SCALE = 1024                       # instrument units per ordinary state tick
H = 512
WEIGHT = np.array([1, 1, 4, 4], dtype=np.int64)
GRID = np.array(list(product((-1, 0, 1), repeat=4)), dtype=np.int64)
I, J = np.array(list(combinations(range(4), 2))).T
# Orthogonal columns on the full product grid. Mean squared motor command
# is 140. The 3*x*x-2 column sums to zero on {-1,0,1}.
F = np.column_stack((np.ones(81, dtype=np.int64), GRID,
                     3*GRID*GRID-2, GRID[:, I]*GRID[:, J]))
G = np.column_stack((np.ones(41, dtype=np.int64), MENU, MENU*MENU-140))
NORMS = (F*F).sum(0)[:, None] * (G*G).sum(0)
COST = GRID**2 @ ((H//WEIGHT)**2 * np.array([4, 2, 64, 32]))
UNIT = 1 << 20
SUB = 1 << 16


def _check(x, shape, limit):
    if (x.dtype != np.int64 or x.shape != shape
            or np.any(x > limit) or np.any(x < -limit)):
        raise ValueError('invalid integer panel, state or command')


def _reference(words, path):
    _check(words, (HORIZON,), 20)
    _check(path, (HORIZON+1, 4), 1 << 29)
    return np.vstack([path[:-1], np.zeros(4, dtype=np.int64)])


def panel(words, path):
    """Return all resets and legal commands for the external instrument."""
    ref = _reference(words, path)
    offsets = GRID*(H//WEIGHT)
    return ref[:, None, None, :]+offsets[None, :, None, :], MENU[None, None, :]


def _rows(observed):
    """One joint outcome per action. Require every action to match exactly."""
    flat = observed.reshape(-1, 41*4)
    classes, labels = np.unique(flat, axis=0, return_inverse=True)
    replay = classes[labels.ravel()].reshape(observed.shape)
    if not np.array_equal(replay, observed):
        raise AssertionError('changed an observed response')
    return replay, dict(contexts=len(flat), classes=len(classes),
                        merged=len(flat)-len(classes), measured=41*len(flat))


def _features(z):
    """Evaluate the same 15 basis functions on actual next observations."""
    h = H*SCALE
    if np.any(abs(z) > 1 << 30):
        raise OverflowError('panel outside integer feature range')
    raw = np.concatenate((np.full((*z.shape[:-1], 1), h*h, dtype=np.int64),
                          z*h, 3*z*z-2*h*h, z[..., I]*z[..., J]), axis=-1)
    divisor = h*h//(1 << 30)
    return (raw+divisor//2)//divisor


def _fit(target, centered):
    """Project using the orthogonal grid sums F.T @ scores @ G.

    Total degree two uses the centered continuation alone to avoid fitting
    the swing endpoint bias as curvature. Lower degrees use the actual
    endpoint. Entries are Python integers before the large products.
    """
    moment = F.T @ target @ G
    quadratic = F.T @ centered @ G
    moment[0, 2] = quadratic[0, 2]
    moment[1:5, 1] = quadratic[1:5, 1]
    moment[5:, 0] = quadratic[5:, 0]
    moment[1:, 2] = 0
    moment[5:, 1] = 0
    return (moment*UNIT + NORMS//2)//NORMS


def _continuation(joint, *, bounded=False, audit=None):
    """Minimize the fitted scores on a finite *hypothetical* command grid.

    The default backup permits extrapolation beyond physical limits. At each
    bit rank three complete alternative scores. No score differences or slopes
    enter the update. Positive quadratic cost makes this a convex search.
    In the bounded control the first trial includes both endpoints. This
    also solves a flat or concave score on that closed interval.
    """
    a, b, c = (F @ joint).T
    if not bounded and np.any(c <= 0):
        raise ValueError('nonconvex fitted score')
    def rank(u):
        return (a-140*c)*SUB*SUB + (b*SUB+c*u)*u
    u = np.zeros(len(a), dtype=object)
    best = rank(u)
    for k in reversed(range(25)):
        old = u
        for candidate in (old-(1 << k), old+(1 << k)):
            if bounded:
                candidate = np.clip(candidate, -20*SUB, 20*SUB)
            score = rank(candidate)
            take = score < best
            best = np.where(take, score, best)
            u = np.where(take, candidate, u)
    if audit is not None:
        audit['backup_points'] += len(u)
        audit['nonpositive_quadratic_points'] += int(np.count_nonzero(c <= 0))
        audit['nonintegral_commands'] += int(np.count_nonzero(u % SUB))
        audit['outside_motor_range'] += int(np.count_nonzero(abs(u) > 20*SUB))
        peak = max(map(abs, u))
        audit['peak_magnitude_subunits'] = max(audit['peak_magnitude_subunits'], peak)
        audit['max_extrapolation_subunits'] = max(audit['max_extrapolation_subunits'],
                                                   peak-20*SUB)
    scale = UNIT*SUB*SUB
    values = (best+scale//2)//scale + COST
    norms = NORMS[:, 0]//len(MENU)
    fitted = (F.T @ values+norms//2)//norms
    fitted[0] = 0                   # common offset cannot change the ranking
    return fitted


class Score:
    def __init__(self, words, path, measured, *, backups=120, bounded=False):
        self.ref = _reference(words, path)
        _check(measured, (HORIZON+1, 81, 41, 4), 1 << 41)
        if type(backups) is not int or not 0 <= backups <= 500:
            raise ValueError('invalid number of upright backups')
        if type(bounded) is not bool:
            raise ValueError('expected a Boolean command bound switch')
        observed, self.audit = _rows(measured)
        self.audit.update(scale=SCALE, radius=(H//WEIGHT).tolist(),
                          upright_backups=backups, relaxed_denominator=SUB,
                          bounded=bounded, backup_points=0, nonpositive_quadratic_points=0,
                          nonintegral_commands=0,
                          outside_motor_range=0, peak_magnitude_subunits=0,
                          max_extrapolation_subunits=0)
        successor = self.ref[np.minimum(np.arange(HORIZON+1)+1, HORIZON)]
        z = observed-successor[:, None, None, :]*SCALE
        cycle = TICK*SCALE
        z[..., :2] = (z[..., :2]+cycle//2) % cycle-cycle//2
        centered = z[HORIZON-1] - wrap(path[-1])*SCALE
        centered = _features(centered*WEIGHT)
        features = _features(z*WEIGHT)
        nominal = np.r_[words, 0]
        p = np.zeros(15, dtype=object)
        rows = []
        for t in reversed(range(HORIZON+1+backups)):
            i = min(t, HORIZON)
            actual = features[i].astype(object)
            even = centered.astype(object) if i == HORIZON-1 else actual
            price = 300000*(MENU-nominal[i])**2
            total = (actual @ p + (1 << 29))//(1 << 30) + price
            second = (even[..., 5:] @ p[5:] + (1 << 29))//(1 << 30) + price
            joint = _fit(total, second)
            if t <= HORIZON:
                # Pure state terms are common to all 41 choices. Drop them.
                action_rows = (joint[:5] @ G.T + UNIT//2)//UNIT
                rows.append(action_rows-action_rows[:, 20:21])
            # No earlier action depends on a backup before frame zero.
            if t:
                p = _continuation(joint, bounded=bounded, audit=self.audit)
        self.bound = max(max(map(abs, row.ravel())) for row in rows)
        dtype = np.int64 if self.bound < 1 << 63 else object
        self.rows = np.array(rows[::-1], dtype=dtype)

    def command(self, state, t):
        _check(state, (len(state), 4), 1 << 29)
        if not isinstance(t, (int, np.integer)) or t < 0:
            raise ValueError('invalid tick')
        i = min(t, HORIZON)
        deviation = error(state, self.ref[i])*WEIGHT
        x = np.column_stack((np.full(len(state), H, dtype=np.int64), deviation))
        if x.size and self.bound*5*int(abs(x).max()) >= (1 << 63):
            x = x.astype(object)
        return MENU[(x @ self.rows[i]).argmin(1)]
