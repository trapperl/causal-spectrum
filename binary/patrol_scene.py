"""014–018. Hidden mechanics, nuisance changes and reference-view goals.

One episode is 128 commands. A change at zero-based time t affects the
motion for command t and the resulting image. Position and velocity carry
across the change. Only the evaluator reads regime IDs or event masks.
"""
from operator import index

import numpy as np

import diagnose_vision as optics
import glide_scene as env
import glide_vision as vision


LENGTH = 128
PATTERNS = {'014': (0, 1, 2, 0), '015': (0, 1, 2, 3, 4, 5),
            '016': (0, 1, 2, 1, 0, 1), '017': (0, 1, 2, 3, 4, 5),
            '018': (0, 1, 2, 1, 0, 1)}


def _schedule(study, base, n):
    rng = env.stream(base, 1000)
    stable = rng.permutation(n) < n//4
    if study == '014':
        when = rng.integers([13, 47, 84], [24, 60, 96], size=(n, 3))
    else:
        stride, jitter = (19, 6) if study == '015' else (21, 7)
        when = 14 + stride * np.arange(5) + rng.integers(jitter, size=(n, 5))
    event = np.zeros((n, LENGTH), bool)
    event[np.arange(n)[:, None], when] = True
    event[stable] = False
    pattern = PATTERNS[study]
    stage = event.cumsum(1)
    returned = np.array([v in pattern[:j] for j, v in enumerate(pattern)])
    return stable, event, event & returned[stage], np.asarray(pattern)[stage]


def _turn(motor, angle, rng):
    # Rotate both axes together and retain orthogonality despite gain asymmetry.
    scale = rng.uniform(.76, 1.24, size=(len(motor), 2, 1))
    return (motor @ env._rotation(np.deg2rad(angle))) * scale


def _flow(motor, old, rng):
    n = len(motor)
    rotation = env._rotation(rng.choice([-1., 1.], n) * rng.uniform(.31, .58, n))
    return dict(motor=motor, inertia=rotation * rng.uniform(.33, .55, (n, 1, 1)),
                current=rng.uniform(-.21, .21, (n, 4, 2)), drift=old['drift'])


def _bank(study, base, old):
    rng = env.stream(base, 1001)
    motor = old['motor']
    n = len(motor)
    bank = [old]
    if study == '015':
        # Five novel directions in random order, without adjacent near duplicates.
        grid = rng.permuted(np.tile(np.arange(1, 6), (n, 1)), axis=1)
        for angle in (60 * grid + rng.uniform(-8., 8., grid.shape)).T:
            bank.append(_flow(_turn(motor, angle, rng), old, rng))
    else:
        sign = rng.choice([-1., 1.], n)
        b = _turn(motor, sign * rng.uniform(55., 105., n), rng)
        c = _turn(motor, -sign * rng.uniform(55., 105., n), rng)
        # Half in expectation reverse one axis in B and the other in C.
        reverse = rng.random(n) < .5
        axis = rng.integers(2, size=n)
        reversed_pair = np.where(axis[:, None, None] == np.arange(2)[:, None], -motor, motor)
        b[reverse] = reversed_pair[reverse]
        c[reverse] = -reversed_pair[reverse]
        bank.extend([dict(old, motor=b), _flow(b if study == '014' else c, old, rng)])
        if study == '017':
            # Preserve the recalled controls exactly but invalidate their passive dynamics.
            for i in (1, 0, 2):
                source = bank[i]
                turn = env._rotation(rng.choice([-.25, .25], n))
                flow = source['current'] + rng.uniform(-.14, .14, (n, 4, 2))
                bank.append(dict(source, inertia=.68 * (source['inertia'] @ turn),
                                 current=flow.clip(-.26, .26)))
    return {key: np.stack([m[key] for m in bank], axis=1) for key in old}


def _camera(base, n, stable):
    rng = env.stream(base, 1002)
    pose = np.zeros((n, 3, 3), int)
    pose[:, 1, 0] = rng.integers(1, 4, n)
    pose[:, 2, 0] = 1 + pose[:, 1, 0] % 3
    pose[:, 1:, 1:] = rng.integers(3, 30, (n, 2, 2))
    style = np.tile([1., 1.12], (n, 3, 1))
    style[:, 1:, 0] = rng.uniform(.22, .48, (n, 2))
    widths = np.column_stack([rng.uniform(.72, .90, n), rng.uniform(1.45, 1.95, n)])
    style[:, 1:, 1] = rng.permuted(widths, axis=1)
    visible = np.ones((n, LENGTH), bool)
    # One dropout in each 16-command interval, independently of the switch schedule.
    missing = 16 * np.arange(8) + rng.integers(16, size=(n, 8))
    visible[np.arange(n)[:, None], missing] = False
    visible[stable] = True
    return pose, style, visible


def world(study, base, n):
    """Give each paired policy a common warmup, goals, regime law and noise."""
    n = index(n)
    if study not in PATTERNS or n <= 0 or n % 4:
        raise ValueError('Expected study 014–018 and a positive multiple of four worlds')
    old, _, _ = env.machines(base, n)
    bg = vision.scene(base, n)
    stable, event, returned, regimes = _schedule(study, base, n)
    start = env.start(base, n, 1003)
    after = env.step(old, *start, np.zeros(n, int))
    warm = vision.render(bg, np.stack([start[0], after[0]], axis=1), env.stream(base, 1004))
    rng = env.stream(base, 1005)
    jumps = rng.uniform(7., 15., (n, 4, 2)) * rng.choice([-1., 1.], (n, 4, 2))
    goals = (after[0][:, None] + jumps.cumsum(1)) % 32
    images = vision.render(bg, goals, env.stream(base, 1006))
    w = dict(base=base, old=old, bg=bg, start=after, warm=warm, goals=goals,
             goal_images=images, stable=stable, event=event, return_event=returned,
             regimes=regimes, bank=_bank(study, base, old), visible=np.ones((n, LENGTH), bool))
    if study == '018':
        w['pose'], w['style'], w['visible'] = _camera(base, n, stable)
    return w


def _ids(w, t):
    if not 0 <= index(t) < LENGTH:
        raise ValueError('Command outside patrol')
    return np.arange(len(w['bg'])), w['regimes'][:, t]


def motion(w, t):
    """Use with glide_scene.step on the current state, without resetting it."""
    ids = _ids(w, t)
    return {k: group[ids] for k, group in w['bank'].items()}


def render(w, t, xy):
    """Render the post-command frame using the same noise draw for each policy."""
    ids = _ids(w, t)
    pos = np.asarray(xy)
    if pos.shape != (len(w['bg']), 2):
        raise ValueError('Expected one (x,y) per world')
    rng = env.stream(w['base'], 1100 + t)
    if 'pose' not in w:
        return vision.render(w['bg'], pos[:, None], rng)
    style = w['style'][ids]
    style[~w['visible'][:, t], 0] = 0.
    return optics.render(w['bg'], pos[:, None], rng, w['pose'][ids], style)
