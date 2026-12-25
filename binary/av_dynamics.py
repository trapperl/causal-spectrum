"""Identify a two-link acceleration law from three-frame RGB clips and commands.

The data generator alone has access to the simulated mechanism. The fitter
receives calibrated imagery, the applied motor inputs and the sampling period.
"""
import numpy as np

import av_camera
import free_plan


TRAIN = 8192
VALID = 1024


def clips(seed, count=TRAIN+VALID, batch=128):
    """Independent resets. Stream short clips to bound peak camera memory."""
    from bridge_rig import plant

    rng = np.random.default_rng(seed)
    initial = rng.uniform(-1., 1., (count, 4))*[np.pi, np.pi, 10., 10.]
    commands = rng.integers(-20, 21, size=(count, 2))/4.
    for i in range(0, count, batch):
        z = initial[i:i+batch]
        u = commands[i:i+batch]
        poses = [z[:, :2]]
        for torque in u.T:
            z = plant(z, torque)
            poses.append(z[:, :2])
        # q is absolute, r is relative. The camera sees two absolute link tilts.
        yield av_camera.frame(np.stack(poses, axis=1).cumsum(axis=-1)), u


def _wrap(angle):
    return (angle+np.pi) % (2*np.pi)-np.pi


def examples(camera, frames, commands):
    """Turn three measured poses into one (q,r,v,w,u) -> (dv/dt,dw/dt) row."""
    actions = np.asarray(commands, float)
    angles = av_camera.observe(camera, frames)
    if (angles.ndim != 3 or angles.shape[1:] != (3, 2)
            or actions.shape != (len(angles), 2) or not np.isfinite(actions).all()):
        raise ValueError('Each three-frame clip needs two finite commands')
    angles[..., 1] = _wrap(angles[..., 1]-angles[..., 0])
    # With velocity-first integration, displacement divided by the frame
    # interval is the rate at the *end* of that interval.
    rates = _wrap(np.diff(angles, axis=1))/free_plan.DT
    context = np.column_stack((angles[:, 1], rates[:, 0], actions[:, 1]))
    acceleration = (rates[:, 1]-rates[:, 0])/free_plan.DT
    return context, acceleration


def learn(camera, movies, seed=4016, split=TRAIN):
    """Fit from an iterable of (RGB frame batches, control histories)."""
    import free_fit

    batches = [examples(camera, frames, commands) for frames, commands in movies]
    x, y = (np.concatenate(parts) for parts in zip(*batches, strict=True))
    if not free_fit.SIZE < split < len(x):
        raise ValueError('Need training and held-out calibration examples')
    law, = free_fit.fit((x[:split], y[:split]), (x[split:], y[split:]))
    plan = free_plan.plan(law, seed)
    if not plan['feasible']:
        raise ValueError('Swing did not meet the feasibility tolerance')
    compact = dict(linear=law.weights[:3].tolist(), freq=law.freq.tolist(),
                   weights=law.coeff.tolist(), factor=law.factor,
                   position=int(law.position) if law.index >= 0 else -1)
    return dict(law=compact, residual=plan['residual'],
                **{k: plan[k].tolist() for k in ('path', 'gain', 'bias')})


def fit(camera, seed=4016):
    return learn(camera, clips(seed), seed)
