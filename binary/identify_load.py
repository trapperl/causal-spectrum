"""Learn local changes in joint rates after attaching a lighter or heavier tip.

Each clip has two shared frames, then one frame for each matched outcome.
The three outcomes use the same state and command at the branch point.
Only the clip generator can access the simulated state and body parameters.
"""
import numpy as np

import av_camera
import av_model
from free_plan import DT


COUNT = 4096
SEED = 75193


def clips(seed=SEED, count=COUNT, batch=128):
    """Generate RGB calibration clips with known branch order and commands."""
    from pend_discover import LENGTHS, step
    from trio_arm import NOMINAL

    rng = np.random.default_rng(seed)
    z = rng.uniform(-1., 1., (count, 4))*[.09, .07, 1., 1.2]
    commands = rng.integers(-20, 21, count)/4
    bodies = np.tile(NOMINAL, (3, 1))
    bodies[1:, 0] = [1.05, .13]
    for start in range(0, count, batch):
        old = z[start:start+batch]
        u = commands[start:start+batch]
        now = step(NOMINAL, LENGTHS, old, 0.)
        after = step(bodies, LENGTHS, now[:, None], u[:, None])
        states = np.concatenate([old[:, None], now[:, None], after], axis=1)
        yield av_camera.frame(av_model.absolute(states)), u


def examples(camera, frames, commands):
    """Map measured displacements to velocities using velocity-first integration."""
    poses = av_model.joints(av_camera.observe(camera, frames))
    u = np.asarray(commands, float)
    if poses.shape != (len(poses), 5, 2) or u.shape != (len(poses),) or not np.isfinite(u).all():
        raise ValueError('Expected five views and one branch command per clip')
    rates = av_model.wrap(poses[:, 1]-poses[:, 0])/DT
    x = np.column_stack((poses[:, 1], rates, u))
    # At the split, equal starting poses cancel in the rate difference.
    y = av_model.wrap(poses[:, 3:]-poses[:, 2:3])/DT
    return x, y


def learn(camera, movies):
    """Fit two near-upright rate corrections from image sequences alone."""
    rows = [examples(camera, frames, commands) for frames, commands in movies]
    x, y = (np.concatenate(parts) for parts in zip(*rows, strict=True))
    weights, _, rank, _ = np.linalg.lstsq(x, y.reshape(len(x), 4), rcond=None)
    if rank != 5:
        raise ValueError('Calibration did not excite all five inputs')
    heavy, light = weights.T.reshape(2, 2, 5)
    return dict(slope=heavy.tolist(), light=light.tolist())


def fit(model):
    return learn(model['camera'], clips())
