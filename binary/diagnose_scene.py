"""013. Hidden world generator. Nothing here is imported by the learner."""
import numpy as np

import diagnose_vision as optics
import glide_scene as env
import glide_vision as vision


WATCH = 20


def world(base, n):
    if n <= 0 or n % 32:
        raise ValueError('Expected balanced sets of 32 worlds')
    old, _, _ = env.machines(base, n)
    rng = env.stream(base, 800)
    # Randomized factorial schedule, including the unchanged control.
    order = rng.permutation(n)
    labels = (order[:, None] >> np.arange(5)) % 2 == 1
    camera, appearance, motor, inertia, flow = labels.T
    pose = np.column_stack((rng.integers(4, size=n), rng.integers(3, 30, (n, 2))))
    pose[~camera] = 0
    width = np.where(rng.random(n) < .5, rng.uniform(.72, .90, n), rng.uniform(1.45, 1.95, n))
    style = np.column_stack((rng.uniform(.22, .48, n), width))
    style[~appearance] = (1., 1.12)
    new = {name: value.copy() for name, value in old.items()}
    # Half the motor cases in each block reverse exactly one pair. In the
    # remaining cases both axes change by different strengths and angles.
    # Within every pair of 32-world factorials give each motor fault set
    # one reversal and one two-axis change. Solo pilot panels alternate by parity.
    rev = motor & (((order//32 + labels.sum(1)) % 2) == 1)
    axes = np.broadcast_to(motor[:, None], (n, 2)).copy()
    axes[rev, rng.integers(2, size=rev.sum())] = False
    for j in range(2):
        angle = rng.uniform(55., 120., n)*rng.choice([-1, 1], n)
        gain = rng.choice([.68, 1.32], n)
        # Use correlated angles to avoid frequent near-parallel control axes.
        if j == 0:
            common = angle
        else:
            angle = common + rng.choice([-1, 1], n)*rng.uniform(15., 36., n)
        mat = old['motor'] @ env._rotation(np.deg2rad(angle))
        new['motor'][motor, j] = (mat[:, j]*gain[:, None])[motor]
    new['motor'][rev] = np.where(axes[rev, :, None], -1., 1.)*old['motor'][rev]
    turn = env._rotation(rng.uniform(.34, .68, n)*rng.choice([-1., 1.], n))
    scale = rng.uniform(.27, .50, n)
    new['inertia'][inertia] = (turn*scale[:, None, None])[inertia]
    new['current'][flow] = rng.uniform(-.26, .26, (n, 4, 2))[flow]
    return dict(old=old, new=new, pose=pose, style=style, labels=labels, axes=axes,
                reversal=rev, switch=rng.integers(4, 13, size=n), bg=vision.scene(base, n))


def watch(base, w):
    n = len(w['bg'])
    start = env.start(base, n, 801)
    commands = env.stream(base, 802).integers(5, size=(n, WATCH))
    warm = env.movie(w['old'], start, np.zeros((n, 1), int))
    pos, vel = warm[:, 1], (warm[:, 1]-warm[:, 0]+16) % 32-16
    seq = list(warm.transpose(1, 0, 2))
    for t, a in enumerate(commands.T):
        changed = t >= w['switch']
        motion = {k: np.where(changed.reshape((n,)+(1,)*(v.ndim-1)), w['new'][k], v)
                  for k, v in w['old'].items()}
        pos, vel = env.step(motion, pos, vel, a)
        seq.append(pos)
    xy = np.stack(seq, axis=1)
    images = vision.render(w['bg'], xy, env.stream(base, 803))
    transformed = optics.render(w['bg'], xy, env.stream(base, 803), w['pose'], w['style'])
    post = np.arange(WATCH+2)[None, :] >= w['switch'][:, None]+2
    return (pos, vel), commands, xy, np.where(post[..., None, None], transformed, images)
