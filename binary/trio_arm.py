"""038–040. Integrate, identify and control a horizontal two-link arm."""
from itertools import product

import numpy as np

from glide_experiment import _count
from glide_scene import stream


DT = .02
START = np.array([0., np.pi/2, 0., 0.])
CAL_NOISE = np.array([.001, .001, .012, .012])
NOISE = 6*CAL_NOISE
NOMINAL = np.array([.45, .28, .10])
LIMIT = np.array([1.8, .55])
SWITCH = np.array(list(product((3, 4, 5), repeat=2)))
CALIBRATION = np.repeat([[1.5, .4], [1.5, -.4], [-1.5, -.4], [-1.5, .4],
                         [-1.5, 0.], [0., -.4], [1.5, .4], [1.5, 0.]], 6, axis=0)
SENSOR = np.array([.009, .009, .06, .06])
# Eight unit torque directions, four sign patterns and both initial signs.
_ANGLES = np.arange(16)*np.pi/8
PROBES = .5*np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=1)
_SIGNS = np.repeat([[1, i, j] for i, j in product((-1, 1), repeat=2)], 6, axis=1)
PROBES = (_SIGNS[None, :, :, None]*PROBES[:, None, None]).reshape(-1, 18, 2)


def terms(p, angle, v, w, coupled=True):
    """Return M11, M12, M22 and the two inertial forces at q2=angle."""
    h = .12*(.325+p)
    k = h*np.cos(angle)
    d = .09*(.65/3+p)
    a = .16*(1/3+.65+p)+d+2*k
    s = h*np.sin(angle)
    if not coupled:
        return a, 0., d, 0., 0.
    return a, d+k, d, -s*w*(2*v+w), s*v*v


def integrate(params, u, start=START, *, coupled=True):
    """Symplectic-Euler style update with all forces evaluated at the old state."""
    params, u, start = (np.asarray(i, float) for i in (params, u, start))
    if (params.shape[-1:] != (3,) or start.shape[-1:] != (4,) or u.ndim < 2
            or u.shape[-1] != 2 or np.any(params < 0)):
        raise ValueError('Expected nonnegative parameters, torque pairs and four-state start')
    shape = np.broadcast_shapes(params.shape[:-1], u.shape[:-2], start.shape[:-1])
    path = np.empty((*shape, u.shape[-2]+1, 4))
    path[..., 0, :] = start
    p, f, g = np.moveaxis(params, -1, 0)
    q, r, v, w = np.moveaxis(start, -1, 0)
    for j, (x, y) in enumerate(np.moveaxis(u, (-2, -1), (0, 1)), start=1):
        a, b, d, m, l = terms(p, r, v, w, coupled)
        s, t = x-f*v-m, y-g*w-l
        scale = DT/(a*d-b*b)
        v, w = v+scale*(d*s-b*t), w+scale*(a*t-b*s)
        q, r = q+DT*v, r+DT*w
        path[..., j, :] = np.stack((q, r, v, w), axis=-1)
    return path


def inverse(state, accel, params, coupled=True):
    """Torques from a prescribed state and acceleration."""
    _, r, v, w = np.moveaxis(state, -1, 0)
    x, y = np.moveaxis(accel, -1, 0)
    p, f, g = np.moveaxis(params, -1, 0)
    a, b, d, m, l = terms(p, r, v, w, coupled)
    return np.stack((a*x+b*y+m+f*v, b*x+d*y+l+g*w), axis=-1)


def fit(obs):
    """Solve integrated inverse dynamics, linear in payload and two drag terms."""
    if obs.shape[-2:] != (len(CALIBRATION)+1, 4):
        raise ValueError('Expected one complete calibration')
    z = obs.copy()
    z[..., 0, :] = START
    state = z[..., :-1, :]
    accel = np.diff(z[..., 2:], axis=-2)/DT
    bias = inverse(state, accel, np.zeros(3))
    x = np.stack([inverse(state, accel, v)-bias for v in np.eye(3)], axis=-1)
    y = CALIBRATION-bias
    scale = np.array([.006, .002])
    x = (DT*x.cumsum(axis=-3)/scale[:, None]).reshape((*obs.shape[:-2], -1, 3))
    y = (DT*y.cumsum(axis=-2)/scale).reshape((*obs.shape[:-2], -1, 1))
    xt = x.swapaxes(-1, -2)
    ridge = np.diag([4., 8., 20.])**2
    out = np.linalg.solve(xt@x+ridge, xt@y+(ridge@NOMINAL)[:, None])
    return np.clip(out[..., 0], [.01, .01, .01], [1., .60, .25])


def calibrate(params, base, noise=NOISE):
    states = integrate(params, CALIBRATION)
    return fit(states+stream(base, 3821).normal(size=states.shape)*noise)


def templates(params, start, target, ticks, coupled=True):
    """Use discrete boundary conditions to build nine feedforward plans."""
    split = (SWITCH*(ticks//8))[None, :, None]
    q, v = start[:, None, None, :2], start[:, None, None, 2:]
    a = (2*(target[:, None, None]-q)/DT-(ticks+split-1)*v)/(DT*split*ticks)
    b = (-v/DT-a*split)/(ticks-split)
    accel = np.where(np.arange(ticks)[None, None, :, None] < split, a, b)
    vel = v+DT*accel.cumsum(axis=-2)
    pos = q+DT*vel.cumsum(axis=-2)
    goal = np.concatenate((pos, vel), axis=-1)
    states = np.roll(goal, 1, axis=-2)
    states[:, :, 0] = start[:, None]
    torque = inverse(states, accel, params[:, None, None], coupled)
    # Each actuator receives one mean command per four ticks.
    held = torque.reshape((*torque.shape[:2], ticks//4, 4, 2)).mean(axis=-2)
    return np.clip(held.repeat(4, axis=-2), -LIMIT, LIMIT)


def plan(params, start, target, ticks, rank, coupled=True):
    u = templates(params, start, target, ticks, coupled)
    pred = integrate(params[:, None], u, start[:, None], coupled=coupled)[..., -1, :]
    goal = np.column_stack((target, np.zeros_like(target)))
    idx = rank(pred*[1., 1., .12, .12], goal).argmin(axis=1)
    return u[np.arange(len(idx)), idx]


STUDIES = ('038', '039', '040')
METHODS = ('direction', 'trace', 'motion', 'uniform')
ARMS = {'038': ('learned', 'nominal', 'diagonal', 'swapped', 'oracle'),
        '039': ('replan', 'open', 'diagonal', 'nominal', 'stale'),
        '040': METHODS+('blind',)}
GROUPS = {'038': {k: ARMS['038'] for k in ('goal', 'precise', 'large', 'forecast')},
          '039': {k: ARMS['039'] for k in ('goal', 'precise', 'large', 'goal_hit',
                                           'goal_clean', 'large_hit', 'large_clean')},
          '040': {k: ARMS['040'] for k in ('identify', 'shoulder', 'elbow')}}
GROUPS['040'].update(forecast=ARMS['040']+('midpoint',), exchange=('reversal',),
                     bent=ARMS['040'], right_angle=ARMS['040'])


def comparisons(study):
    return 2*len(METHODS) if study == '040' else len(ARMS[study])*len(SWITCH)


def outcomes(last, target):
    err = np.abs(last[:, :2]-target).max(1)
    speed = np.abs(last[:, 2:]).max(1)
    return dict(goal=(err <= .04) & (speed <= .35),
                precise=(err <= .02) & (speed <= .175),
                large=(err > .15) | (speed > 1.))


def _control(study, base, n, rank, guard, trace):
    rng = stream(base, 3822)
    truth = rng.uniform([.05, .10, .04], [.85, .46, .16], size=(n, 3))
    learned = calibrate(truth, base)
    start = np.broadcast_to(START, (n, 4))
    nominal = np.broadcast_to(NOMINAL, truth.shape)
    target = START[:2]+rng.choice([-1, 1], (n, 2))*rng.uniform(.16, .52, (n, 2))
    actual, actions = {}, {}
    if study == '038':
        models = dict(learned=learned, nominal=nominal, diagonal=learned,
                      swapped=np.roll(learned, 1, axis=0), oracle=truth)
        audit = np.repeat(rng.uniform(-1, 1, (n, 8, 4, 2))*[1.5, .4], 6, axis=-2)
        end = integrate(truth[:, None], audit)[..., -1, :2]
        for name, params in models.items():
            guard()
            actions[name] = plan(params, start, target, 32, rank, name != 'diagonal')
            actual[name] = integrate(truth, actions[name])
    else:
        first = plan(learned, start, target, 32, rank)
        prefix = integrate(truth, first[:, :16])
        hit = rng.permutation(n) < n//2
        kick = rng.uniform(.35, .75, (n, 2))*rng.choice([-1, 1], (n, 2))*hit[:, None]
        middle = prefix[:, -1].copy()
        middle[:, 2:] += kick
        noise = rng.normal(size=middle.shape)*NOISE
        sensed = middle+noise
        stale = prefix[:, -1]+noise
        actions['open'] = first
        for name in ('replan', 'diagonal', 'nominal', 'stale'):
            guard()
            suffix = plan(nominal if name == 'nominal' else learned,
                          stale if name == 'stale' else sensed, target, 16, rank, name != 'diagonal')
            actions[name] = np.concatenate((first[:, :16], suffix), axis=1)
        for name, u in actions.items():
            tail = integrate(truth, u[:, 16:], middle)
            actual[name] = np.concatenate((prefix[:, :-1], tail), axis=1)
    totals = {k: {} for k in GROUPS[study]}
    for name, path in actual.items():
        scores = outcomes(path[:, -1], target)
        for k, arr in scores.items():
            totals[k][name] = _count(arr)
        if study == '038':
            pred = integrate(models[name][:, None], audit, coupled=name != 'diagonal')
            totals['forecast'][name] = _count(abs(pred[..., -1, :2]-end).max(-1) <= .025)
        else:
            for k in ('goal', 'large'):
                totals[k+'_hit'][name] = _count(scores[k][hit])
                totals[k+'_clean'][name] = _count(scores[k][~hit])
    if trace is not None:
        trace.update(truth=truth.tolist(), target=target.tolist(), fit=learned.tolist(),
                     actions={a: x.tolist() for a, x in actions.items()},
                     paths={a: x.tolist() for a, x in actual.items()})
        if study == '039':
            trace.update(kick=kick.tolist(), sensed=sensed.tolist())
    main = ARMS[study][0]
    model = dict(study=study, dt=DT, params=learned[0].tolist(), goal=target[0].tolist(),
                 torque=actions[main][0, ::4].tolist(), hold=4)
    if study == '039':
        model['midpoint'] = sensed[0].tolist()
    return totals, model


def probe_policy(bank, axis, uniform, start):
    """Contrast a requested diagonal of the sensitivity Gram matrix with its trace."""
    end = integrate(bank[:, :, None], PROBES, start[:, None, None])[..., -1, :]
    delta = (end[:, 1::2]-end[:, ::2])/SENSOR
    sensitivity = np.square(delta).sum(axis=-1)
    movement = np.square((end.mean(1)-start[:, None])/SENSOR).sum(axis=-1)
    picks = dict(direction=sensitivity[np.arange(len(axis)), axis].argmax(1),
                 trace=sensitivity.sum(1).argmax(1),
                 motion=movement.argmax(1), uniform=uniform)
    return picks, end, sensitivity


def _probe(base, n, rank, guard, trace):
    rng = stream(base, 4020)
    center = rng.uniform([.1, .21, .075], [.8, .35, .125], size=(n, 3))
    truth = np.repeat(center[:, None], 4, axis=1)
    truth[:, :2, 1] += rng.uniform(.05, .10, (n, 1))*[-1, 1]
    truth[:, 2:, 2] += rng.uniform(.012, .030, (n, 1))*[-1, 1]
    bank = calibrate(truth, base, CAL_NOISE)
    group = rng.permutation(n) % 4
    axis = group % 2
    bent = group >= 2
    start = np.tile(START, (n, 1))
    start[bent, 1] = 2.3
    hidden = rng.integers(2, size=n)
    row = np.arange(n)
    ids = 2*axis[:, None]+np.arange(2)
    selected = truth[row, 2*axis+hidden]
    picks, end, score = probe_policy(bank, axis, rng.integers(len(PROBES), size=n), start)
    # Center on the start before whitening to preserve the no-motion origin.
    noise = rng.normal(size=(n, 4))
    choices = dict(blind=np.zeros(n, int))
    for name, j in picks.items():
        guard()
        actual = integrate(selected, PROBES[j], start)[:, -1]
        cand = end[row[:, None], ids, j[:, None]]
        choices[name] = rank((cand-start[:, None])/SENSOR, (actual-start)/SENSOR+noise).argmin(1)
    out = {}
    for name, mask in [('identify', np.ones(n, bool)), ('shoulder', axis == 0), ('elbow', axis == 1),
                       ('bent', bent), ('right_angle', ~bent)]:
        out[name] = {a: _count((v == hidden)[mask]) for a, v in choices.items()}
    s0, s1 = score.transpose(1, 0, 2)
    left, right = s0.argmax(1), s1.argmax(1)
    out['exchange'] = dict(reversal=_count((s0[row, left]-s0[row, right] > 1e-8)
                                           & (s1[row, right]-s1[row, left] > 1e-8)))
    audit = np.repeat(rng.uniform(-1, 1, (n, 8, 4, 2))*[1.5, .4], 6, axis=-2)
    actual = integrate(selected[:, None], audit)[..., -1, :2]
    pred = integrate(bank[row[:, None], ids][:, :, None], audit[:, None])[..., -1, :2]
    forecasts = {name: pred[row, j] for name, j in choices.items()}
    forecasts['midpoint'] = pred.mean(1)
    out['forecast'] = {a: _count(abs(v-actual).max(-1) <= .025) for a, v in forecasts.items()}
    if trace is not None:
        trace.update(bank=bank.tolist(), start=start.tolist(), axis=axis.tolist(), hidden=hidden.tolist(),
                     picks={k: j.tolist() for k, j in picks.items()},
                     choices={k: j.tolist() for k, j in choices.items()})
    return out, dict(study='040', dt=DT, bank=bank[0].tolist(), axis=int(axis[0]),
                     start=start[0].tolist(), noise=SENSOR.tolist(),
                     probe=PROBES[picks['direction'][0], ::6].tolist(), hold=6)


def run(study, base, n, rank, guard, trace=None):
    if study not in STUDIES or n < 16 or n % 16:
        raise ValueError('Expected 038, 039 or 040 and a positive multiple of 16')
    guard()
    if study == '040':
        return _probe(base, n, rank, guard, trace)
    return _control(study, base, n, rank, guard, trace)
