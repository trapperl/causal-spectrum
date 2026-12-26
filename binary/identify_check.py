"""Hidden changes, paired camera streams and control evaluation. No policy code."""
from dataclasses import dataclass

import numpy as np

import av_camera
import av_model as av
import av_world
from bridge_sessions import tilt
import gravity_check as reference
import gravity_model
import identify_model as model
from pend_discover import step, LENGTHS
from trio_arm import NOMINAL

FRESH_SEED = 87510307
PER = 64
OUT = reference.BASE/'identify'
END = reference.END


@dataclass
class Test:
    seed: int
    schedule: reference.Schedule
    truth: np.ndarray
    value: np.ndarray
    disturbance: np.ndarray
    impulse: np.ndarray


def previous(case):
    """Use exactly the published timings, impacts and noises of Gravity Lab."""
    family, value = {'drag': (3, 2.1), 'motor': (2, .68), 'reverse': (1, -1.),
                     'normal': (0, 1.)}[case]
    n, seed = reference.N, reference.SEED
    return Test(seed, reference.setup(n, seed), np.full(n, family), np.full(n, value),
                np.full(n, -1), np.zeros(n))


def fresh(per=PER, seed=FRESH_SEED):
    """New matched schedules, one hidden component changes per trial."""
    if per < 8 or per % 8:
        raise ValueError('Use complete blocks of eight')
    rng = np.random.default_rng([seed, 872])
    s = reference.setup(per, seed)
    # Repeat all exogenous inputs in the same order for the three families.
    schedule = reference.Schedule(*(np.concatenate([x]*3) for x in vars(s).values()))
    truth = np.repeat([2, 3, 4], per)
    value = []
    for lo, hi in [((.57, .78), (1.22, 1.48)), ((.39, .65), (1.7, 2.3)),
                   ((.14, .25), (.72, 1.04))]:
        value.extend([*rng.uniform(*lo, per//2), *rng.uniform(*hi, per//2)])
    when = rng.integers(350, 370, per)
    # Silent push during the change, in addition to the audible one on return.
    impulse = -np.sign(s.force)*np.where(s.site == 0, .055, .030)*rng.uniform(1., 2.4, per)
    return Test(seed, schedule, truth, np.array(value), np.tile(when, 3), np.tile(impulse, 3))


def strike(z, site, amount, mass):
    """Impulse at the current load. Solve M(q) delta = J_x(q)^T p."""
    q, r = z[:, :2].T
    d = .3**2*(.65/3+mass)
    u = .4**2*(1/3+.65+mass)
    k = .4*.3*(.325+mass)*np.cos(r)
    m = np.stack([u+2*k+d, k+d, k+d, d], axis=1).reshape(-1, 2, 2)
    b = site*.3*np.cos(q+r)
    rhs = np.column_stack((.4*np.cos(q)+b, b))*amount[:, None]
    out = z.copy()
    out[:, 2:] += np.linalg.solve(m, rhs[..., None])[..., 0]
    return out


def run(checkpoint, bank, study, mode, record=None):
    s = study.schedule
    n = len(s.hit)
    video = np.random.default_rng([study.seed, 421])
    old = mode == 'previous'
    agent = gravity_model.Batch(checkpoint, n) if old else model.Batch(checkpoint, bank, n, mode, horizon=END)
    z = s.initial.copy()
    params = np.tile(NOMINAL, (n, 1))
    log = np.zeros((END+1, n, 10))
    diagnoses = np.zeros((END+1, n), int)
    last, reason = np.zeros(n, int), np.zeros(n, int)
    u, probe = np.zeros(n), np.zeros(n)
    for t in range(END+1):
        live = reason == 0
        if not live.any():
            break
        hit = s.hit == t
        if t:
            active = np.where((s.change <= t) & (t < s.back), study.truth, 0)
            params[:, 0] = np.where(active == 4, study.value, NOMINAL[0])
            params[:, 1:] = NOMINAL[1:]*np.where(active == 3, study.value, 1.)[:, None]
            torque = u*np.where(active == 2, study.value, 1.)
            gravity = 9.81*np.where(active == 1, study.value, 1.)
            push = study.disturbance == t
            if push.any():
                z[push] = strike(z[push], s.site[push], study.impulse[push], params[push, 0])
            if hit.any():
                z[hit] = av_world.strike(z[hit], s.site[hit], s.force[hit])
            z = step(params, LENGTHS, z, torque, gravity)
            z[~live] = 0.
            _, fail = reference.judge(z, t)
            reason[live] = fail[live]
            last[live] = t
        jitter = video.normal(size=(n//3 if study.disturbance[0] >= 0 else n, 2))*.0003
        if len(jitter) != n:
            jitter = np.tile(jitter, (3, 1))
        frames = av_camera.frame(av.absolute(z)+jitter)
        audio = np.zeros_like(s.sound)
        audio[hit] = s.sound[hit]
        before = u
        u = agent.act(frames, audio)
        if not np.isfinite(z).all() or not np.isfinite(agent.estimate).all():
            raise ValueError('Nonfinite state')
        # Record the setting actually used to choose the NEXT action. The
        # preceding motor command and tap have already reached the plant.
        cause = (agent.scale != 1.).astype(int) if old else agent.cause
        diagnoses[t] = agent.tracker.cause if old else cause
        log[t] = np.column_stack([z, agent.estimate[:, :2], cause, before, agent.scale, probe])
        if old:
            tap = 1.5*(-1)**(t//12) if t >= 160 and t % 12 == 0 else 0.
            probe = np.full(n, tap)
        else:
            probe = agent.tap
        if record is not None:
            record(t, frames, audio, agent)
        agent.estimate[reason != 0] = 0.
        u[reason != 0] = 0.
    return log, diagnoses, last, reason


def measure(study, log, diagnoses, last, reason):
    s = study.schedule
    t = np.arange(len(log))[:, None]
    live = t <= last
    mid = live & (t >= s.change) & (t < s.back)
    cause = log[:, :, 6].astype(int)
    correct = (cause == study.truth) & ((cause != 4) |
              ((log[:, :, 8] > 1.) == (study.value > NOMINAL[0])))
    correct &= (cause != 1) | (log[:, :, 8] < 0.)
    good = (mid & (t >= s.back-50) & correct).sum(0)
    early = ((t < s.change) & (cause != 0) & live).any(0)
    wrong = ((cause != 0) & ~correct & mid).any(0)
    false_field = ((cause == 1) & (study.truth != 1) & mid).any(0)
    restored = (live & (t < s.hit) & (t >= s.hit-10) & (cause == 0)).sum(0) == 10
    final = (live & (t > END-50) & (cause == 0)).sum(0) == 50
    passed = (good >= 40) & restored & final & (reason == 0)
    delay = reference.first(correct, s.change, np.minimum(last+1, s.back), 5)
    recover = reference.first(cause == 0, s.back, np.minimum(last+1, s.hit), 5)
    classes = np.stack([((diagnoses == k) & mid & (t >= s.back-50)).sum(0)
                        for k in range(5)], axis=1)
    majority = np.where(classes.max(1) > 25, classes.argmax(1), -1)
    # Requests are measured before the plant's hidden motor gain. Compare
    # squared torque over an equal horizon only for matched surviving runs.
    valid = live & (t > 160)
    effort = (log[:, :, 7]**2*valid).sum(0)
    budget = (log[:, :, 9]**2*valid).sum(0)
    peak = np.rad2deg(np.where(live & (t >= 160), tilt(log[:, :, :4]), 0.).max(0))
    return dict(fail=reason, end=last, peak=peak.round(5), early=early.astype(int),
                correct_ticks=good, diagnosis=majority, delay=delay, recall=recover,
                wrong=wrong.astype(int), false_field=false_field.astype(int),
                passed=passed.astype(int), clean=(passed & ~wrong & ~early).astype(int),
                effort=effort, taps=budget)
