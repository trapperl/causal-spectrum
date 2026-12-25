"""Rescale the learned pose force and rebuild feedback for the upright target.

The model assumes that gravity multiplies all acceleration terms that survive
at zero speed and zero command. The fitted Fourier coefficients, including
those for motors, drag and centrifugal terms, stay unchanged.
"""
import numpy as np

import bridge_rig
from free_plan import DT


def effect(rig, z):
    """Return the one-step state increment attributable to the nominal field."""
    pose = np.array(z, dtype=float, copy=True)
    pose[..., 2:] = 0.
    dv = bridge_rig.predict(rig, pose, 0.)[..., 2:]
    return np.concatenate((DT*dv, dv), axis=-1)


def predict(rig, z, u, scale):
    """A signed multiplier of +1 recovers the original learned transition."""
    normal = bridge_rig.predict(rig, z, u)
    return normal+(np.asarray(scale, float)-1.)[..., None]*effect(rig, z)


def _bounded(scale):
    # The finite-horizon upright design loses stabilizability for weak
    # positive fields. Limit gain growth there. No zero-gravity hold claim.
    s = np.clip(np.asarray(scale, float), -1.65, 1.65)
    if not np.isfinite(s).all():
        raise ValueError('Invalid gravity estimate')
    return np.where((s > 0.) & (s < .2), .2, s)


def feedback(rig, scale):
    """Compute joint feedback by the 141-step upright Riccati recursion."""
    scale = _bounded(scale)
    h = 1.e-6
    d = h*np.eye(5)
    # Central differences about the upright state. The pose-only term
    # changes two Jacobian columns and leaves the command column intact.
    f = bridge_rig.predict(rig, d[:, :4], d[:, 4])
    g = bridge_rig.predict(rig, -d[:, :4], -d[:, 4])
    jac = (f-g).T/(2*h)
    a = np.broadcast_to(jac[:, :4], scale.shape+(4, 4)).copy()
    a[..., :2] += (scale-1.)[..., None, None]*(jac[:, :2]-np.eye(4, 2))
    b = jac[:, 4]
    at = a.swapaxes(-1, -2)
    q = np.diag([60., 35., .8, .6])
    p = q
    for _ in range(141):
        pb = p@b
        den = .03+pb@b
        vec = (at@pb[..., None])[..., 0]
        gain = -vec/den[..., None]
        p = q+at@p@a+vec[..., :, None]*gain[..., None, :]
        p = .5*(p+p.swapaxes(-1, -2))
    # Keep the original action exactly at normal gravity irrespective of
    # numerical roundoff in the finite differences and matrix products.
    return np.where((scale == 1.)[..., None], rig['gain'][-1], gain)


class Feedback:
    """Interpolate a grid of gains generated from one immutable checkpoint."""

    def __init__(self, rig):
        self.table = feedback(rig, np.arange(-33, 34)/20)

    def __call__(self, scale):
        index = 33+20*_bounded(scale)
        low = np.floor(index).astype(int)
        high = np.minimum(low+1, len(self.table)-1)
        return self.table[low]+(index-low)[..., None]*(self.table[high]-self.table[low])
