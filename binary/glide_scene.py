"""012. Simulator only. Its continuous state and coefficients stay on the scoring side."""
from operator import index

import numpy as np

SIDE = 32.
PUSH = np.array([[0., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.]])


def stream(base, part):
    return np.random.default_rng([12900, index(base), index(part)])


def _rotation(radians):
    c, s = np.cos(radians), np.sin(radians)
    return np.stack((c, s, -s, c), axis=-1).reshape(-1, 2, 2)


def machines(base, n):
    """Return initial and changed mechanics. A change affects only the motor."""
    if n <= 0 or n % 2:
        raise ValueError('Use an even positive number of worlds')
    rng = stream(base, 0)
    damp = rng.uniform(.52, .79, n)
    turn = rng.uniform(-.2, .2, n)
    thrust = rng.uniform(.88, 1.22, n)
    angle = rng.uniform(-np.pi, np.pi, n)
    inertia = _rotation(turn)*damp[:, None, None]
    motor = _rotation(angle)*thrust[:, None, None]
    drift = rng.uniform(-.07, .07, (n, 2))
    # Half the worlds have a spatially varying current. Its orientation is hidden.
    current = rng.uniform(-.18, .18, (n, 4, 2))
    field = rng.permutation(n) < n//2
    current[~field] = 0
    offset = rng.uniform(75., 160., n) * rng.choice([-1., 1.], n)
    before = dict(inertia=inertia, motor=motor, drift=drift, current=current)
    after = dict(before, motor=motor @ _rotation(np.deg2rad(offset)))
    return before, after, field


def start(base, n, part):
    rng = stream(base, part)
    return rng.uniform(0, SIDE, (n, 2)), rng.uniform(-1., 1., (n, 2))


def step(mechanics, pos, vel, action):
    """Advance an independent world on a continuous periodic arena, in pixel units."""
    phase = 2*np.pi*pos/SIDE
    modes = np.stack((np.sin(phase[:, 0]), np.cos(phase[:, 0]),
                      np.sin(phase[:, 1]), np.cos(phase[:, 1])), axis=1)
    force = (PUSH[action, :, None]*mechanics['motor']).sum(axis=1)
    passive = (vel[:, :, None]*mechanics['inertia']).sum(axis=1)
    flow = (modes[:, :, None]*mechanics['current']).sum(axis=1)
    speed = np.clip(passive + force + flow + mechanics['drift'], -6., 6.)
    return (pos+speed) % SIDE, speed


def movie(before, start_state, commands, after=None, change=None):
    pos, vel = start_state
    frames = [pos]
    for t, action in enumerate(commands.T):
        motion = before
        if after is not None:
            motion = dict(before, motor=np.where((t >= change)[:, None, None],
                                                  after['motor'], before['motor']))
        pos, vel = step(motion, pos, vel, action)
        frames.append(pos)
    return np.stack(frames, axis=1)
