"""Short-range visual dead reckoning from RGB and the last four tics of controls.

One full turn is 256, clockwise from +x toward +y. Positions use an arbitrary
local scale. A sustained walk on open ground advances about 16 per decision.
All calibration constants are priors. Occlusion, sliding along walls and
textureless rooms make this estimate drift, so keep an independent visual
check for revisits and call correct only after a confident match.
"""

import numpy as np


WALK, RUN, STRAFE, FULL_TURN = 16, 32, 13, 256
_UNIT = 1024


def _round(n, d):
    """Nearest integer, symmetric for left and right."""
    return (n + d // 2) // d if n >= 0 else -((-n + d // 2) // d)


def _sin(phase):
    """Bhaskara's rational sine, scaled by _UNIT. Half-heading ticks per phase."""
    t = phase % 256
    u = t * (256 - t)
    value = _round(_UNIT * 16 * u, 5 * 256**2 - 4 * u)
    return -value if phase % 512 >= 256 else value


def _turn_samples():
    # Approximate a 90 degree horizontal field of view on the 80-column grid.
    # Project common rays into each candidate right turn. A left turn uses a
    # mirrored grid. The overlap stays in view throughout the search.
    y, x = np.mgrid[-17:6:2, -6:29]
    maps = []
    for yaw in range(24):
        sin, cos = _sin(2 * yaw), _sin(2 * yaw + 128)
        depth = x * sin + 40 * cos
        col = 40 + (40 * (x * cos - 40 * sin) + depth // 2) // depth
        row = 25 + (40 * y * _UNIT + depth // 2) // depth
        maps.append((80 * row + col).ravel())
    return np.asarray(maps)


_RAYS = _turn_samples()


def _picture(rgb):
    # Two diagonal samples per 4x4 patch, excluding the status bar and most
    # weapon motion. Widen before summing and retain no reference to the frame.
    a = rgb[1:144:4, 1::4].astype(np.int16)
    a += rgb[3:144:4, 3::4]
    r, g, b = a.transpose(2, 0, 1)
    return (r + 2*g + b) >> 3


def _residual(delta):
    # Remove a robust common brightness change such as a flash. Work on the
    # last axis so all turning hypotheses can be scored in one pass.
    sample = delta[..., ::8]
    k = sample.shape[-1] // 2
    bias = np.partition(sample, k, axis=-1)[..., k:k+1]
    return np.abs(delta - bias)


def _motion(last, now, turn, prior):
    """Return yaw and support for translation, from zero to sixteen."""
    if turn < 0:
        last, now = last[:, ::-1], now[:, ::-1]
    last, now = last.ravel(), now.ravel()
    change = _residual(now - last)
    yaw = turn * prior
    if turn:
        # Only refine the key-based estimate when a coherent shift explains
        # substantially more of the image than leaving the camera fixed.
        start = prior - 3
        old = last[_RAYS[0]]
        residuals = _residual(now[_RAYS[start:start+7]] - old)
        costs = np.minimum(residuals, 24).sum(axis=1, dtype=np.int32)
        baseline = int(np.minimum(_residual(now[_RAYS[0]] - old), 24).sum())
        best = int(costs.argmin())
        if 4 * int(costs[best]) < 3 * baseline:
            change = residuals[best]
            # Avoid choosing an arbitrary heading in a periodic corridor.
            if 10 * int(costs[best]) < 9 * int(np.partition(costs, 1)[1]):
                yaw = turn * (start + best)
    # A few animated pixels cannot establish translation. Saturate once a
    # fifth of the samples change. Unexplained change alone never drives us.
    active = 100 * int(np.count_nonzero(change >= 4)) // change.size
    return yaw, min(16, max(0, active - 4))


class Odometry:
    """One instance per episode. Update before acting, starting with previous=()."""

    def __init__(self):
        self._last = None
        self._turn = self._held = 0
        self.correct(0, 0, 0)

    def correct(self, x, y, heading):
        """Snap the pose and discard drift velocity, preserving the last view."""
        self.x, self.y, self.heading = int(x), int(y), int(heading) % FULL_TURN
        self._x, self._y = self.x * _UNIT, self.y * _UNIT
        self._vx = self._vy = 0

    def update(self, rgb, previous):
        """Integrate only executed buttons since the previous observation."""
        last, self._last = self._last, _picture(rgb)
        if last is None:
            return
        keys = frozenset(previous)
        forward = ("MOVE_FORWARD" in keys) - ("MOVE_BACKWARD" in keys)
        side = ("MOVE_RIGHT" in keys) - ("MOVE_LEFT" in keys)
        turn = ("TURN_RIGHT" in keys) - ("TURN_LEFT" in keys)
        if "STRAFE" in keys:
            side = max(-1, min(1, side + turn))
            turn = 0
        self._held = self._held + 1 if turn and turn == self._turn else 1
        self._turn = turn
        # A tap turns less than a held key. SPEED increases the sustained rate.
        fast = "SPEED" in keys
        prior = ((6, 16, 20) if fast else (6, 9, 10))[min(2, self._held - 1)]
        yaw, support = _motion(last, self._last, turn, prior)
        mid = 2 * self.heading + yaw
        self.heading = (self.heading + yaw) % FULL_TURN
        cos, sin = _sin(mid + 128), _sin(mid)
        forward *= RUN if fast else WALK
        side *= STRAFE * (2 if fast else 1)
        # A small inertial tail in world coordinates. Visually static frames
        # cancel both the requested displacement and any remaining slide.
        dx, dy = forward * cos - side * sin, forward * sin + side * cos
        self._vx = _round(support * (self._vx + 7*dx), 16 * 8)
        self._vy = _round(support * (self._vy + 7*dy), 16 * 8)
        self._x += self._vx
        self._y += self._vy
        self.x, self.y = _round(self._x, _UNIT), _round(self._y, _UNIT)
