"""Paired blackout trials. The judge alone owns the plant and the interventions."""
import numpy as np

import av_camera
import av_model as policy
import av_world as world
import bridge_rig
from bridge_sessions import SENSOR, tilt

END = 360
GAPS = (0, 5, 10, 20, 30, 40, 50, 75, 160)
PRIMARY = 20
ARMS = ([(m, gap) for gap in GAPS for m in ('stereo', 'muted', 'quiet')] +
        [(m, PRIMARY) for m in ('swapped', 'mono', 'decoy')] +
        [('direct', 0), ('perfect', 0)])


def setup(n, seed):
    if n <= 0 or n % 4:
        raise ValueError('Need complete blocks of four starts')
    rng, ear, video, sensors = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(4))
    site, sign = np.tile([[0, -1], [0, 1], [1, -1], [1, 1]], (n//4, 1)).T
    strength = rng.random(n)
    start = rng.integers(200, 220, size=n)
    impact = start+rng.integers(5, size=n)
    z = np.zeros((n, 4))
    z[:, :2] = [np.pi, 0.] + rng.uniform(-.003, .003, (n, 2))
    return z, site, sign, strength, start, impact, ear, video, sensors


def judge(z, t):
    """First violation ends this trial. Bounds apply to both absolute tilts."""
    v, w = z[:, 2:].T
    fast = np.maximum.reduce([abs(v), abs(w), abs(v+w)]) > 25
    angle = tilt(z) if t >= 160 else np.zeros(len(z))
    return angle, np.select([fast, angle > .35, (t > END-50) & (angle > .08)], [1, 2, 3])


def run(model, n, seed, mode, gap, trace=None):
    """All conditions regenerate the same independent streams even on early exits."""
    if (mode, gap) not in ARMS:
        raise ValueError('Unknown intervention')
    z, site, sign, strength, start, impact, ear, video, sensors = setup(n, seed)
    pulse = world.knock(ear, site, sign, strength)
    push = world.impulse(site, sign, strength) if mode not in ('quiet', 'decoy') else np.zeros(n)
    raw = mode in ('direct', 'perfect')
    hidden = np.zeros(n, bool)
    reason = np.zeros(n, int)
    last = np.zeros(n, int)
    peak = np.zeros(n)
    error = np.full(n, np.nan)
    for t in range(END+1):
        live = reason == 0
        if not live.any():
            break
        if t:
            moved = world.strike(z, site, push*(impact == t))
            z[live] = bridge_rig.plant(moved[live], command[live])
            angle, fail = judge(z, t)
            reason[live] = fail[live]
            last[live] = t
            peak = np.maximum(peak, angle)
        if raw:
            estimate = z if mode == 'perfect' else z + sensors.normal(size=(n, 4))*SENSOR
        else:
            returning = hidden
            hidden = (start <= t) & (t < start+gap)
            see = ~hidden & live
            jitter = video.normal(size=(n, 2))*.0003
            rgb = av_camera.frame(policy.absolute(z[see])+jitter[see]) if see.any() else None
            sound = world.noise(ear, n)
            hit = impact == t
            if mode != 'quiet':
                sound[hit] = pulse[hit]
            if mode == 'muted':
                sound.fill(0)
            elif mode == 'swapped':
                sound = sound[:, ::-1]
            elif mode == 'mono':
                sound[:] = np.rint(sound.mean(axis=1, keepdims=True))
            if not t:
                measured = policy.joints(av_camera.observe(model['camera'], rgb))
                estimate = np.column_stack([measured, np.zeros((n, 2))])
            else:
                predicted = bridge_rig.predict(model['rig'], estimate, command)
                estimate = policy.correct(model, predicted, sound, rgb, see, returning)
            # Include the violating frame if a failure occurs on the last dark tick.
            final = live & hidden & (t+1 == start+gap)
            error[final] = tilt(z[final]-estimate[final])
            if trace is not None:
                trace(t, see, rgb, sound, estimate, z)
        estimate = np.where((reason == 0)[:, None], estimate, 0.)
        if not np.isfinite(estimate).all() or not np.isfinite(z).all():
            raise ValueError('Nonfinite trajectory')
        command = policy.command(model, estimate, t)
    return dict(reason=reason, last=last, peak=peak, error=error)
