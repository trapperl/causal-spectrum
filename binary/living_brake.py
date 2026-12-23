"""059. Fixed-duration, measured-rate braking between live attempts."""
import numpy as np


TICKS = 600


def choose(sensed, j):
    """Return one quantized base torque per sensed (q, r, v, w) state."""
    q, r, v, w = np.moveaxis(np.asarray(sensed), -1, 0)
    request = -1.5*v
    if j == 0:
        # Pure rate feedback leaves an exactly inverted equilibrium unchanged.
        inverted = (np.cos(q) > 0.) | (np.cos(q+r) > 0.)
        slow = (abs(v) < .25) & (abs(w) < .25)
        request = np.where(inverted & slow, 1., request)
    return np.clip(np.rint(4*request)/4, -5., 5.)
