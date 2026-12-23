"""045–047. Detect and adapt to hidden changes during single-motor balance."""
import numpy as np

import trio_balance as pend
from glide_experiment import _count
from glide_scene import stream


STUDIES = ('045', '046', '047')
T = pend.TICKS
LOOK = 24
CHECKS = tuple(range(56, 161, 8))
GRID = np.linspace(.05, .85, 9)
DETECT = ('robust', 'raw', 'empirical', 'silent', 'always', 'oracle')
ACTIVE = ('adaptive', 'stale', 'fixed', 'always', 'empirical', 'oracle')
GROUPS = {'045': {k: DETECT for k in ('correct', 'detected', 'prompt', 'early',
                                       'false_alarm', 'push_false', 'quiet_false')}}
for _s in ('046', '047'):
    GROUPS[_s] = {k: ACTIVE for k in ('settle', 'balance', 'changed', 'stable', 'changed_push',
                                     'changed_quiet', 'same_push', 'same_quiet', 'harm', 'rescue')}
    GROUPS[_s].update({k: ('adaptive', 'empirical')
                       for k in ('detected', 'false_alarm', 'early', 'accurate')})


def comparisons(study):
    return T*len(pend.TORQUES)*(1 if study == '045' else len(ACTIVE))


def scenario(study, base, n):
    """Construct paired swaps inside each changed subgroup. Keep the payload multiset."""
    rng = stream(base, 4510)
    prior = rng.uniform([.05, .10, .04], [.85, .46, .16], (n, 3))
    group = rng.permutation(n) % 4
    changed, push = group >= 2, group % 2 == 1
    after = prior.copy()
    for k in (2, 3):
        rows = rng.permutation(np.flatnonzero(group == k))
        low = rng.uniform(.05, .45, n//8)
        high = .90-low if study == '047' else low+.40
        prior[rows, 0] = np.concatenate((low, high))
        after[rows, 0] = np.concatenate((high, low))
    transfer = study == '047'
    event = rng.integers(96, 113, n) if transfer else rng.integers(64, 81, n)
    shove_at = event if transfer else np.full(n, 120)
    kick = rng.uniform(.20, .55, (n, 2))*rng.choice([-1, 1], (n, 2))*push[:, None]
    start = rng.uniform(-1., 1., (n, 4))*[.05, .05, .12, .12]
    start[:, 1] -= start[:, 0]
    read = pend.calibrate(prior, rng.normal(size=(n, len(pend.CAL)+1, 4))*pend.NOISE)
    noise = rng.normal(size=(n, T, 4))*pend.NOISE
    return prior, after, pend.fit(read), changed, push, event, shove_at, kick, start, noise


def measure(old, obs, actions, robust=True):
    """Compare measured joint-speed changes to predictions at candidate payloads."""
    if obs.shape != (len(old), LOOK+1, 4) or actions.shape != (len(old), LOOK):
        raise ValueError('Expected a complete window of past transitions')
    params = np.repeat(old[:, None, :], len(GRID)+1, axis=1)
    params[:, 1:, 0] = GRID
    pred = pend.step(params[:, :, None], obs[:, None, :-1], actions[:, None])
    delta = (obs[:, None, 1:, 2:]-pred[..., 2:])/.03
    err = np.square(delta).sum(axis=-1)
    if robust:
        err = np.minimum(err, 12.)
    cost = err.sum(axis=-1)
    idx = cost[:, 1:].argmin(1)
    gain = cost[:, 0]-cost[np.arange(len(idx)), idx+1]
    alarm = (gain > 14.) & (abs(GRID[idx]-old[:, 0]) >= .12)
    return alarm, idx


def features(obs, u):
    if obs.shape != (*u.shape[:-1], u.shape[-1]+1, 4):
        raise ValueError('Expected one extra sensor sample')
    return np.concatenate((obs[:, :-1], u[:, :, None]), axis=2), np.diff(obs[..., 2:], axis=1)


def signature(obs, u):
    """Data-only transition fit on early measured state and command pairs."""
    x, y = features(obs, u)
    xt = x.swapaxes(1, 2)
    penalty = np.diag((.03/np.array([.6, .6, .2, .2, .5]))**2)
    covariance = np.linalg.inv(xt@x+penalty)
    return covariance@xt@y, covariance


def empirical(reference, obs, u):
    response, covariance = reference
    x, y = features(obs, u)
    variance = .03**2*(1.+((x@covariance)*x).sum(-1))
    error = np.square(y-x@response).sum(-1)/variance
    return np.minimum(error, 12.).mean(1) > 3.


def feedback(params):
    """Continuous first minimizer of the 044 Bellman quadratic."""
    a, b, p = pend.value(params)
    bp = b.swapaxes(1, 2)@p
    return -(bp@a/(pend.PRICE+bp@b))[:, 0]


def choose(gains, sensed, rank):
    # Completing the scalar square leaves a common positive multiplier.
    desired = np.clip(np.sum(gains*sensed, axis=-1).ravel(), -5., 5.)
    options = np.broadcast_to(pend.TORQUES[None, :, None], (len(desired), len(pend.TORQUES), 1))
    return pend.TORQUES[rank(options, desired[:, None]).argmin(1)].reshape(gains.shape[:-1])


def simulate(study, base, n, rank, guard, trace):
    prior, after, fit, changed, push, event, shove_at, kick, start, noise = scenario(study, base, n)
    watch = study == '045'
    rows = np.arange(n)
    stale = feedback(fit)
    if watch:
        gains = stale[None].copy()
        tests = ('robust', 'raw', 'empirical')
    else:
        fixed = np.broadcast_to(feedback(pend.NOMINAL[None]), stale.shape)
        oracle = feedback(prior)
        oracle_new = feedback(after)
        gains = np.stack((stale, stale, fixed, stale, stale, oracle))
        tests = ('adaptive', 'always', 'empirical')
        models = np.repeat(fit[:, None], len(GRID), axis=1)
        models[:, :, 0] = GRID
        bank = feedback(models.reshape(-1, 3)).reshape(n, len(GRID), 4)
    count = len(gains)
    alarm = {k: np.full(n, T+1) for k in tests}
    estimate = {k: fit[:, 0].copy() for k in tests}
    live = np.ones((count, n), bool)
    states = np.empty((count, n, T+1, 4))
    sensed = np.empty((count, n, T, 4))
    actions = np.empty((count, n, T))
    states[:, :, 0] = start
    for j in range(T):
        if j % 20 == 0:
            guard()
        current = states[:, :, j]
        current[..., 2:] += kick*(shove_at == j)[:, None]*live[..., None]
        sensed[:, :, j] = current+noise[:, j]
        if j == 48:
            i = 0 if watch else ACTIVE.index('empirical')
            reference = signature(sensed[i, :, :49], actions[i, :, :48])
        if j in CHECKS:
            for name in tests:
                i = 0 if watch else ACTIVE.index(name)
                obs = sensed[i, :, j-LOOK:j+1]
                u = actions[i, :, j-LOOK:j]
                if name == 'empirical':
                    flag = empirical(reference, obs, u)
                    if not watch:
                        _, idx = measure(fit, obs, u)
                else:
                    flag, idx = measure(fit, obs, u, name != 'raw')
                    if name == 'always':
                        flag = np.ones(n, bool)
                update = live[i] & flag
                if name != 'always':
                    update &= alarm[name] > T
                first = update & (alarm[name] > T)
                alarm[name][first] = j
                if not watch:
                    estimate[name][first] = GRID[idx[first]]
                    gains[i, update] = bank[rows[update], idx[update]]
        if not watch:
            gains[-1, event == j] = oracle_new[event == j]
        torque = choose(gains, sensed[:, :, j], rank)
        actions[:, :, j] = np.where(live, torque, 0.)
        truth = np.where((j >= event)[:, None], after, prior)
        nxt = pend.step(truth, current, actions[:, :, j])
        states[:, :, j+1] = np.where(live[..., None], nxt, current)
        live &= pend.tilt(nxt) <= pend.FALL
    settled = live & (pend.tilt(states[:, :, -50:]) <= pend.SETTLE).all(2)
    if trace is not None:
        names = ('stale',) if watch else ACTIVE
        trace.update(paths={k: path.tolist() for k, path in zip(names, states)},
                     actions={k: u.tolist() for k, u in zip(names, actions)},
                     prior=prior.tolist(), after=after.tolist(), fit=fit.tolist(), event=event.tolist(),
                     kick=kick.tolist(), shove_at=shove_at.tolist(), changed=changed.tolist(),
                     alarm={k: v.tolist() for k, v in alarm.items()},
                     estimate={} if watch else {k: v.tolist() for k, v in estimate.items()},
                     settled={k: v.tolist() for k, v in zip(names, settled)})
    model = dict(study=study, dt=pend.DT, checks=list(CHECKS), window=LOOK,
                 fit=fit[0].tolist(), gain=stale[0].tolist(), grid=GRID.tolist())
    return model, live, settled, changed, push, event, after[:, 0], alarm, estimate


def run(study, base, n, rank, guard, trace=None):
    if study not in STUDIES or n < 16 or n % 16:
        raise ValueError('Expected adaptation study and multiple of 16')
    model, live, ok, changed, push, when, payload, alarm, estimate = simulate(
        study, base, n, rank, guard, trace)
    out = {k: {} for k in GROUPS[study]}
    watch = study == '045'
    if watch:
        alarm.update(silent=np.full(n, T+1), always=np.full(n, CHECKS[0]),
                     oracle=np.where(changed, when+1, T+1))
    for name, time in alarm.items():
        if not watch and name == 'always':
            continue
        fired = time <= T
        detected = (time > when) & fired
        out['detected'][name] = _count(detected[changed])
        out['early'][name] = _count((time <= when)[changed])
        out['false_alarm'][name] = _count(fired[~changed])
        if watch:
            out['correct'][name] = _count(np.where(changed, detected, ~fired))
            out['prompt'][name] = _count((detected & (time <= when+24))[changed])
            out['push_false'][name] = _count(fired[~changed & push])
            out['quiet_false'][name] = _count(fired[~changed & ~push])
        else:
            out['accurate'][name] = _count((detected & (abs(estimate[name]-payload) <= .1))[changed])
    if not watch:
        stale = ok[ACTIVE.index('stale')]
        for i, name in enumerate(ACTIVE):
            for metric, mask in [('changed', changed), ('stable', ~changed),
                                 ('changed_push', changed & push), ('changed_quiet', changed & ~push),
                                 ('same_push', ~changed & push), ('same_quiet', ~changed & ~push)]:
                out[metric][name] = _count(ok[i, mask])
            out['balance'][name] = _count(live[i])
            out['settle'][name] = _count(ok[i])
            out['harm'][name] = _count(~ok[i] & stale)
            out['rescue'][name] = _count(ok[i] & ~stale)
    return out, model
