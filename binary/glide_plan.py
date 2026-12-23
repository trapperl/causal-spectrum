"""012. Exact four-press lookahead on a quantized 32-pixel torus.

Only the fitted weights, estimated motion and goal enter planning. Score each
sequence by the sum of its four post-press squared distances plus twice its
terminal squared speed. All costs are integers in (1/256 pixel)^2 units.
"""
from itertools import product

import numpy as np


HORIZON = 4
BRAKE = 2
SCALE = 256
PERIOD = 32*SCALE
MAX_SPEED = 6*SCALE
SHIFT = 12
COEFF = 1 << SHIFT
ACTIONS = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)], np.int64)
CANDIDATES = np.array(list(product(range(len(ACTIONS)), repeat=HORIZON)), np.int64)
# One shared host table avoids floating-point trigonometry on the device.
SIN = np.rint(SCALE*np.sin((2*np.pi/PERIOD)*np.arange(PERIOD))).astype(np.int64)
TRIG = np.column_stack((SIN, np.roll(SIN, -PERIOD//4)))


def _points(value, n):
    value = np.asarray(value, np.float64)
    if value.shape != (n, 2) or not np.isfinite(value).all():
        raise ValueError('Expected finite coordinates of shape (N, 2)')
    return np.rint((value % 32)*SCALE).astype(np.int64)[:, None, :] % PERIOD


def _inputs(weights, pos, vel):
    w = np.asarray(weights, np.float64)
    v = np.asarray(vel, np.float64)
    if (w.ndim != 3 or not len(w) or w.shape[1:] != (9, 2) or
            v.shape != (len(w), 2) or not np.isfinite(w).all() or not np.isfinite(v).all()):
        raise ValueError('Expected finite weights (N, 9, 2) and velocities (N, 2)')
    if np.max(np.abs(w)) >= 2**50 or np.max(np.abs(v)) >= 2**54:
        raise ValueError('Out of fixed-point range')
    w = np.rint(w*COEFF).astype(np.int64)
    v = np.rint(v*SCALE).astype(np.int64)[:, None, :]
    # Include the initial velocity even if the estimate exceeds the physical
    # speed cap. Only the next velocity is clipped by the dynamics.
    bound = 7*SCALE + 2*max(MAX_SPEED, int(np.max(np.abs(v))))
    if int(np.max(np.abs(w)))*bound + COEFF >= 2**63:
        raise ValueError('Fixed-point motion could overflow')
    offset = (w[:, None, 0] + ACTIONS @ w[:, 3:5])*SCALE
    return w, _points(pos, len(w)), v, offset


def _step(w, p, v, offset, trig):
    """Expand each parent by all requested actions in order, sharing its drift."""
    n = len(p)
    phase = trig[p].reshape(n, -1, 4)
    drift = v[..., :1]*w[:, None, 1] + v[..., 1:]*w[:, None, 2]
    for i in range(4):
        drift += phase[..., i:i+1]*w[:, None, 5+i]
    raw = drift[:, :, None, :] + offset[:, None, :, :]
    # Round to nearest, ties to even for either sign, using arithmetic shifts.
    rounded = (raw + (COEFF//2-1) + ((raw >> SHIFT) & 1)) >> SHIFT
    speed = rounded.clip(-MAX_SPEED, MAX_SPEED)
    position = (p[:, :, None, :] + speed) & (PERIOD-1)
    return position.reshape(n, -1, 2), speed.reshape(n, -1, 2)


def predict(weights, pos, vel, actions):
    """Apply one chosen action per trajectory. Return position and velocity in pixels."""
    w, p, v, offset = _inputs(weights, pos, vel)
    a = np.asarray(actions)
    if (a.shape != (len(w),) or a.dtype.kind not in 'iu' or
            a.min() < 0 or a.max() >= len(ACTIONS)):
        raise ValueError('Expected one integer action in 0..4 per trajectory')
    p, v = _step(w, p, v, offset[np.arange(len(w)), a][:, None, :], TRIG)
    return p[:, 0]/SCALE, v[:, 0]/SCALE


def _norm2(z):
    return z[..., 0]*z[..., 0] + z[..., 1]*z[..., 1]


def _scores(inputs, target, horizon, torch=None):
    w, p, v, offset = inputs
    n = len(w)
    total = np.zeros((n, 1), np.int64)
    trig = TRIG
    if torch is not None:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        w, p, v, offset, target, total, trig = (
            torch.from_numpy(a).to('cuda') for a in (w, p, v, offset, target, total, trig))
    for _ in range(horizon):
        p, v = _step(w, p, v, offset, trig)
        delta = ((p-target+PERIOD//2) & (PERIOD-1)) - PERIOD//2
        step_cost = _norm2(delta).reshape(n, -1, len(ACTIONS))
        total = (total[:, :, None] + step_cost).reshape(n, -1)
    if horizon == HORIZON:
        total += BRAKE*_norm2(v)
    return total if torch is None else total.cpu().numpy()


def costs(weights, pos, vel, goal, torch=None, verify=False):
    """Return all 625 trajectory scores in lexicographic action order."""
    inputs = _inputs(weights, pos, vel)
    target = _points(goal, len(inputs[0]))
    result = _scores(inputs, target, HORIZON, torch)
    if verify and torch is not None:
        np.testing.assert_array_equal(result, _scores(inputs, target, HORIZON), strict=True)
    return result


def select(weights, pos, vel, goal, torch=None, verify=False):
    """Execute just the first action of the first minimum-cost sequence."""
    scores = costs(weights, pos, vel, goal, torch, verify)
    return CANDIDATES[scores.argmin(axis=1), 0]


def greedy(weights, pos, vel, goal):
    """One-step squared distance only. Ties use the lowest action ID."""
    inputs = _inputs(weights, pos, vel)
    return _scores(inputs, _points(goal, len(inputs[0])), 1).argmin(axis=1)
