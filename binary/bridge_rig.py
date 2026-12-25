"""Fit a two-link swing and feedback plan from 057's noisy calibration bench.

The simulator supplies observations to train(). Live control needs only the
returned checkpoint, sensor readings and a clock. Angles q and q+r are
absolute tilts from vertical, while v and w are the rates of q and r.
"""
import numpy as np

import free_plan


def _bench():
    """Physical settings belong to training data generation and scoring only."""
    from pend_discover import LENGTHS
    from trio_arm import NOMINAL
    return NOMINAL, LENGTHS


def train(seed=4021):
    """Learn a Fourier acceleration law and optimize one trajectory from rest."""
    import free_control

    params, lengths = _bench()
    samples = free_control.observations(params[None], lengths[None], np.random.default_rng(seed))
    law, = free_control.discover(samples)
    plan = free_plan.plan(law, seed)
    if not plan['feasible']:
        raise ValueError('Swing did not meet the feasibility tolerance')
    # Store only active harmonics. The denominator index addresses this reduced list.
    compact = dict(linear=law.weights[:3].tolist(), freq=law.freq.tolist(),
                   weights=law.coeff.tolist(), factor=law.factor,
                   position=int(law.position) if law.index >= 0 else -1)
    return dict(law=compact, residual=plan['residual'],
                **{k: plan[k].tolist() for k in ('path', 'gain', 'bias')})


def _inputs(z, u):
    state = np.asarray(z, float)
    if state.shape[-1:] != (4,):
        raise ValueError('Expected angles and angular rates')
    return np.broadcast_arrays(*np.moveaxis(state, -1, 0), np.asarray(u, float))


def plant(z, u):
    """Noiseless 20 ms transition for the evaluator, given the applied torque."""
    from pend_discover import step

    q, r, v, w, torque = _inputs(z, u)
    return step(*_bench(), np.stack((q, r, v, w), axis=-1), torque)


def predict(rig, z, u):
    """Predict the same transition with the learned rational Fourier expansion."""
    law = rig['law']
    q, r, v, w, torque = _inputs(z, u)
    phase = np.stack((q, r), axis=-1) @ np.asarray(law['freq']).reshape(-1, 2).T
    s, c = np.sin(phase), np.cos(phase)
    even = np.stack((np.ones_like(v), v*v, v*w, w*w), axis=-1)
    odd = np.stack((v, w, torque), axis=-1)
    terms = np.concatenate((s[..., None]*even[..., None, :],
                            c[..., None]*odd[..., None, :]), axis=-1)
    features = terms.reshape((*v.shape, 7*phase.shape[-1]))
    acc = odd @ law['linear'] + features @ np.reshape(law['weights'], (-1, 2))
    if law['position'] >= 0:
        acc /= 1. + law['factor']*c[..., law['position'], None]
    speed = np.stack((v, w), axis=-1)+free_plan.DT*acc
    angle = np.stack((q, r), axis=-1)+free_plan.DT*speed
    return np.concatenate((angle, speed), axis=-1)


def desired(rig, z, t):
    """Unclipped shoulder torque. At and after the handoff regulate upright."""
    if np.shape(z)[-1:] != (4,):
        raise ValueError('Expected angles and angular rates')
    if isinstance(t, (int, np.integer)) and not isinstance(t, bool) and t >= 0:
        k = min(int(t), free_plan.T)
        path, gain, bias = rig['path'][k], rig['gain'][k], rig['bias'][k]
    else:
        ticks = np.asarray(t)
        if ticks.dtype.kind not in 'iu' or (ticks < 0).any():
            raise ValueError('Invalid controller tick')
        k = np.minimum(ticks.astype(np.uint64), free_plan.T)
        path, gain, bias = (np.asarray(rig[key])[k] for key in ('path', 'gain', 'bias'))
    delta = free_plan.error(z, path)
    return (delta*gain).sum(axis=-1)+bias
