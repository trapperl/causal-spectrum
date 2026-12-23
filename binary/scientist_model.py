"""024. Blind inference from pictures and commands, with reusable response functions."""
from itertools import combinations
import numpy as np

import glide_model as gm
import glide_vision as vision
from scientist_plan import SIGNAL


GRID = np.arange(33)/32
DESIGN = np.cumsum(np.eye(33)[abs(SIGNAL)]*np.sign(SIGNAL)[..., None], axis=1)


def observe(blank, frames):
    """Estimate all four displacements relative to the noisy first exposure."""
    residual = frames - blank.mean(axis=1, keepdims=True)
    peaks, patches = vision._peaks(residual)
    xy = vision._center(peaks, np.maximum(patches-.015, 0.))
    return gm.wrap(xy[:, 1:, 0]-xy[:, :1, 0])


def _prior(length):
    # Smooth odd response pinned at zero and at the known unit reference.
    kernel = np.exp(-.5*((GRID[:, None]-GRID)/length)**2)
    ends = kernel[:, [0, -1]]
    return .32**2*(kernel-ends @ np.linalg.solve(ends[[0, -1]], ends.T))


def hypotheses(operators=()):
    """Zero residual, two flexible alternatives, each saved operator and pairs."""
    names = ['Linear', 'Smooth', 'Flexible']
    kernels = [np.zeros((33, 33)), _prior(.30), _prior(.145)]
    if len(operators) > 4:
        raise ValueError('Up to four stored shapes')
    for size in (1, 2):
        for js in combinations(range(len(operators)), size):
            a = np.asarray([operators[j] for j in js], float)
            if a.shape != (size, 33) or not np.isfinite(a).all() or abs(a).max() > 2:
                raise ValueError('Invalid learned response')
            names.append(' + '.join(f'G{j+1}' for j in js))
            kernels.append(.42**2 * (a.T @ a))
    return names, np.stack(kernels)


def _committee(mu, cov):
    """Five pivoted Cholesky directions. A symmetric pair per direction."""
    n = len(mu)
    rows = np.arange(n)
    work = cov.copy()
    directions = []
    for _ in range(5):
        # Rounding the pivot criterion breaks symmetric ties consistently.
        diagonal = work.diagonal(axis1=1, axis2=2)
        j = diagonal.round(12).argmax(1)
        scale = np.sqrt(np.maximum(1e-14, diagonal[rows, j]))
        v = work[rows, j]/scale[:, None]
        v[scale <= 1e-7] = 0
        work -= v[:, :, None]*v[:, None, :]
        directions.extend((v, -v))
    return np.clip(mu[:, None]+np.stack(directions, axis=1), -3., 3.)


class Scientist:
    """Condition each mathematical explanation on all pictures so far."""

    def __init__(self, n, operators=()):
        self.names, self.kernels = hypotheses(operators)
        self.n = n
        self.trials, self.readings = [], []
        self.winner = np.zeros(n, int)
        self.curve = np.broadcast_to(GRID, (n, 33)).copy()
        self.prob = np.full((n, len(self.names)), 1/len(self.names))
        self.committee = _committee(self.curve, np.broadcast_to(
            self.kernels.mean(0), (n, 33, 33)))

    def update(self, choices, measurements):
        if (choices.shape != (self.n,) or choices.dtype.kind not in 'iu'
                or choices.min() < 0 or choices.max() >= len(SIGNAL)
                or measurements.shape != (self.n, 4) or not np.isfinite(measurements).all()):
            raise ValueError('Expected one four-command observation per world')
        self.trials.append(choices.copy())
        self.readings.append(measurements.copy())
        x = DESIGN[np.stack(self.trials, 1)].reshape(self.n, -1, 33)
        y = np.concatenate(self.readings, axis=1) - x @ GRID
        # Each relative measurement includes the same first-frame error.
        noise = np.kron(np.eye(len(self.trials)), np.eye(4)+np.ones((4, 4)))*.018**2
        k = self.kernels
        cross = x[:, None] @ k
        system = cross @ x[:, None].swapaxes(-1, -2) + noise
        solved = np.linalg.solve(system, cross)
        means = (y[:, None, None, :] @ solved)[:, :, 0, :]
        cov = k - cross.swapaxes(-1, -2) @ solved
        residual = np.linalg.solve(system, y[:, None, :, None])[..., 0]
        log_evidence = -.5*((residual*y[:, None]).sum(2)+np.linalg.slogdet(system)[1])
        self.winner = log_evidence.argmax(1)
        self.curve = np.clip(GRID+means[np.arange(self.n), self.winner], -3., 3.)
        weights = np.exp(log_evidence-log_evidence.max(axis=1, keepdims=True))
        self.prob = weights/weights.sum(axis=1, keepdims=True)
        center = (means*self.prob[..., None]).sum(1)
        offset = means-center[:, None]
        mixture = ((cov + offset[..., None]*offset[:, :, None, :])
                   * self.prob[..., None, None]).sum(1)
        self.committee = _committee(GRID+center, mixture)

    def export(self, i):
        return dict(winner=self.names[self.winner[i]], curve=self.curve[i].tolist(),
                    evidence=dict(zip(self.names, self.prob[i].tolist())))


def evaluate(op):
    """Decode an operator from its coefficients. No expression evaluation."""
    a = np.asarray(op['coef'], float)
    c = float(op['denom'])
    if (a.ndim != 1 or not 1 <= len(a) <= 6 or not np.isfinite(a).all()
            or abs(a).max() > 1e6 or not 0 <= c <= 64):
        raise ValueError('Invalid compressed operator')
    return GRID*(1-GRID**2)*np.polynomial.polynomial.polyval(GRID**2, a)/(1+c*GRID**2)


def compress(y):
    """Search 54 rational forms. Choose the shortest accurate interpolant."""
    t = GRID**2
    train = np.arange(2, 31, 2)
    check = np.arange(1, 31, 2)
    choices = []
    for c in (0., .25, .5, 1., 2., 4., 8., 16., 32.):
        design = (GRID*(1-t)/(1+c*t))[:, None]*t[:, None]**np.arange(6)
        for degree in range(1, 7):
            x = design[:, :degree]
            w = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
            mse = np.mean((x[check] @ w-y[check])**2)
            if abs(w).max() < 1e6:
                choices.append((mse+.00012*(degree+int(c > 0)), degree, c))
    _, width, c = min(choices)
    x = (GRID*(1-t)/(1+c*t))[:, None]*t[:, None]**np.arange(width)
    w = np.linalg.lstsq(x[1:31], y[1:31], rcond=None)[0]
    return dict(coef=w.tolist(), denom=c)


def invent(curves, trials, audit, readings):
    """Discover recurring shapes, align amplitudes and gate them on a fresh probe.

    No target frames, true velocities, class names or hidden parameters enter.
    """
    residual = curves-GRID
    lengths = np.linalg.norm(residual, axis=1)
    unit = residual/np.maximum(1e-9, lengths[:, None])
    available = lengths > .35
    learned, raw = [], []
    similarity = abs(unit @ unit.T)
    while available.any() and len(learned) < 4:
        # Take the most populated remaining cluster. Never assume a class count.
        neighbors = (similarity >= .94) & available[:, None] & available[None, :]
        anchor = neighbors.sum(1).argmax()
        ids = np.flatnonzero(neighbors[anchor])
        if len(ids) < 2:
            break
        available[ids] = False
        signs = np.sign(unit[ids] @ unit[anchor])
        shape = np.median(unit[ids]*signs[:, None], axis=0)
        shape /= np.max(abs(shape))
        op = compress(shape)
        g = evaluate(op)
        if np.max(abs(g)) > 2:
            continue
        # Fit only an amplitude to the six source probes. The seventh was
        # generated independently and is used for acceptance only.
        design = DESIGN[trials[ids]]
        z = design @ g
        beta = ((z*(readings[ids]-design @ GRID)).sum((1, 2)) /
                (.001 + (z*z).sum((1, 2))))
        check = DESIGN[audit[0][ids]]
        error = audit[1][ids]-check @ GRID
        adjusted = error-beta[:, None]*(check @ g)
        if (adjusted**2).sum() < .25*(error**2).sum():
            learned.append(dict(op, members=len(ids)))
            raw.append(shape)
    return learned, raw
