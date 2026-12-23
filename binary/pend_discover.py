"""051–053. Identify, balance and transfer on single-motor double pendulums."""
from itertools import combinations_with_replacement

import numpy as np

from glide_experiment import _count
from glide_scene import stream
import trio_balance as ctrl


DT = ctrl.DT
LENGTHS = np.array([.4, .3])
CUBIC = tuple(combinations_with_replacement(range(5), 3))
CORE = ('u', 'v', 'w', 'sin(q)', 'sin(r)', 'sin(q+r)', 'v² sin(r)', 'vw sin(r)', 'w² sin(r)')
TERMS = CORE+tuple('cos(r) '+s for s in CORE)+(
    'u cos(q)', 'v cos(q)', 'w cos(q)', 'v²', 'vw', 'w²', 'sin(2q)', 'sin(2r)',
    'sin(2q+r)', 'sin(q+2r) cos(q)', 'u sin(r)', 'vw sin(q)')
CUTS = np.array([0., .18, .35, .65])
WORLD = ('sparse', 'dense', 'direct', 'cubic', 'support', 'oracle')
ACTIVE = {
    '052': ('learned', 'kinematic', 'nominal', 'swapped', 'oracle'),
    '053': ('adapted', 'source', 'target', 'swapped', 'oracle')
}
GROUPS = {'051': {k: WORLD for k in ('forecast', 'folded', 'gravity', 'motor', 'velocity')}}
GROUPS['051'].update({k: ('sparse', 'dense', 'direct') for k in
                      ('denominator', 'terms', 'recall', 'decoys')})
for _s, _policies in ACTIVE.items():
    GROUPS[_s] = dict.fromkeys(('balance', 'settle', 'clean', 'recovery', 'stable'),
                                _policies+('passive',))
GROUPS['053'].update(dict.fromkeys(('longer', 'shorter'), ACTIVE['053']+('passive',)))
STUDIES = tuple(GROUPS)


def comparisons(study):
    if study == '051':
        return 4*len(CUTS)
    return len(ACTIVE[study])*ctrl.TICKS*len(ctrl.TORQUES)


def draw(base, n):
    return stream(base, 51000).uniform([.05, .10, .04], [.85, .46, .16], (n, 3))


def step(params, lengths, z, torque, gravity=9.81):
    """The evaluator alone knows rod lengths, payload and viscous forces."""
    p, f, g = np.moveaxis(params, -1, 0)
    a, b = np.moveaxis(lengths, -1, 0)
    q, r, v, w = np.moveaxis(z, -1, 0)
    h = a*b*(.325+p)
    k = h*np.cos(r)
    d = b*b*(.65/3+p)
    u = a*a*(1/3+.65+p)
    y = gravity*b*(.325+p)*np.sin(q+r)
    s = torque+gravity*a*(1.15+p)*np.sin(q)+y-f*v+h*np.sin(r)*w*(2*v+w)
    t = y-g*w-h*np.sin(r)*v*v
    factor = DT/(u*d-k*k)
    v, w = v+factor*(d*s-(d+k)*t), w+factor*((u+d+2*k)*t-(d+k)*s)
    return np.stack([q+DT*v, r+DT*w, v, w], axis=-1)


def oracle(params, lengths):
    """Full-information Jacobian via complex-step differentiation."""
    a = np.eye(5, dtype=complex)*1e-16j
    return (step(params[:, None], lengths[:, None], a[:, :4], a[:, 4]).imag/1e-16).swapaxes(1, 2)


def probes(params, lengths, rng, count, steps=4):
    """Generate noisy reset trajectories. The estimator sees only obs, commands."""
    n = len(params)
    state = rng.uniform(-1., 1., (n, count, 4))*[.075, .075, .8, .8]
    u = rng.uniform(-2., 2., (n, count, steps))
    states = [state]
    for j in range(steps):
        state = step(params[:, None], lengths[:, None], state, u[:, :, j])
        states.append(state)
    path = np.stack(states, axis=2)
    return path+rng.normal(size=path.shape)*ctrl.NOISE, u


def fit_transition(obs, u, prior=None):
    """Integrate increments over each short path, then regress all outputs."""
    if u.ndim != 3 or obs.shape != (*u.shape[:2], u.shape[2]+1, 4):
        raise ValueError('Expected complete four-channel paths and matching torques')
    x = np.concatenate([obs[:, :, :-1], u[..., None]], axis=-1).sum(2)
    y = obs[:, :, -1]-obs[:, :, 0]
    origin = np.eye(4, 5)
    w = origin if prior is None else prior
    residual = y-x @ (w-origin).swapaxes(-1, -2)
    xt = x.swapaxes(1, 2)
    ridge = 1.e-8*np.eye(5) if prior is None else np.diag([.12, .12, 10., 10., .03])
    return w+np.linalg.solve(xt@x+ridge, xt@residual).swapaxes(1, 2)


def kinematics(m):
    out = m.copy()
    out[:, :2] = np.eye(2, 5)+DT*m[:, 2:]
    return out


def policy(matrix):
    """Use 044's planning objective on the supplied transition, whatever its source."""
    a, b = matrix[:, :, :4], matrix[:, :, 4:]
    c = np.array([[1., 0., 0., 0.], [1., 1., 0., 0.],
                  [0., 0., 1., 0.], [0., 0., 1., 1.]])
    q = c.T@np.diag([30., 30., .4, .4])@c
    p = np.broadcast_to(q, a.shape)
    for _ in range(ctrl.HORIZON-1):
        v = p@b
        p = q+a.swapaxes(1, 2)@(p-(v@v.swapaxes(1, 2))/(ctrl.PRICE+b.swapaxes(1, 2)@v))@a
        p = .5*(p+p.swapaxes(1, 2))
    root = np.linalg.cholesky(p).swapaxes(1, 2)
    left, right = root@a, root@b
    gain = (right.swapaxes(1, 2)@left)/(ctrl.PRICE+right.swapaxes(1, 2)@right)
    return (left, right), gain


def _balance(study, base, n, rank, guard, trace):
    params = draw(base, n)
    nominal = np.broadcast_to(LENGTHS, (n, 2))
    source = fit_transition(*probes(params, nominal, stream(base, 52001), 256))
    rng = stream(base, 52002)
    split = rng.permutation(n) % 4
    long = split >= 2
    if study == '052':
        lengths = nominal
        truth = oracle(params, lengths)
        fixed = np.tile(np.concatenate(ctrl.linear(ctrl.NOMINAL[None]), axis=-1), (n, 1, 1))
        estimators = [source, kinematics(source), fixed, np.roll(source, 1, axis=0), truth]
    else:
        scale = rng.uniform(.15, .30, (n, 2))*np.where(long[:, None], 1, -1)
        lengths = nominal*(1+scale)
        truth = oracle(params, lengths)
        obs, u = probes(params, lengths, stream(base, 53001), 32)
        adapted = fit_transition(obs, u, source)
        estimators = [adapted, source, fit_transition(obs, u), np.roll(adapted, 1, axis=0), truth]
    start = rng.uniform(-1., 1., (n, 4))*[.05, .05, .12, .12]
    start[:, 1] -= start[:, 0]
    hit = split % 2 == 1
    kick = rng.uniform(.2, .55, (n, 2))*rng.choice([-1, 1], (n, 2))*hit[:, None]
    noise = rng.normal(size=(n, ctrl.TICKS, 4))*ctrl.NOISE
    labels = ACTIVE[study]+('passive',)
    factors, gain = policy(np.concatenate(estimators))
    gain = gain.reshape(len(estimators), n, 1, 4)
    # Ideal continuous-valued feedback on the true local system, evaluation only.
    jac = truth[None, :, :, :4]-truth[None, :, :, 4:] @ np.concatenate(
        [gain, np.zeros((1, n, 1, 4))])
    stable = abs(np.linalg.eigvals(jac)).max(axis=-1) < 1.
    states = np.empty((len(labels), n, ctrl.TICKS+1, 4))
    states[:, :, 0] = start
    live = np.ones((len(labels), n), bool)
    actions = np.zeros((len(labels), n, ctrl.TICKS))
    for j in range(ctrl.TICKS):
        if j % 20 == 0:
            guard()
        z = states[:, :, j]
        if j == ctrl.KICK_AT:
            z[:, :, 2:] += kick*live[:, :, None]
        sensed = (z[:-1]+noise[:, j]).reshape(-1, 4)
        torque = ctrl.choose(factors, sensed, rank).reshape(-1, n)
        actions[:-1, :, j] = np.where(live[:-1], torque, 0.)
        nxt = step(params, lengths, z, actions[:, :, j])
        states[:, :, j+1] = np.where(live[..., None], nxt, z)
        live &= ctrl.tilt(nxt) <= ctrl.FALL
    settled = live & (ctrl.tilt(states[:, :, -50:]) <= ctrl.SETTLE).all(2)
    rows = dict(balance=live, settle=settled, clean=settled[:, ~hit], recovery=settled[:, hit],
                stable=stable)
    if study == '053':
        rows.update(longer=settled[:, long], shorter=settled[:, ~long])
    totals = {k: {name: _count(r) for name, r in zip(labels, vals)} for k, vals in rows.items()}
    if trace is not None:
        def by_policy(arr):
            return {name: x.tolist() for name, x in zip(labels, arr)}
        trace.update(paths=by_policy(states), actions=by_policy(actions), truth=params.tolist(),
                     lengths=lengths.tolist(), kick=kick.tolist(), fit=estimators[0].tolist(),
                     balanced=by_policy(live), settled=by_policy(settled))
    return totals, dict(study=study, dt=DT, transition=estimators[0][0].tolist(),
                        gain=gain[0, 0, 0].tolist(), source=source[0].tolist(),
                        price=ctrl.PRICE, horizon=ctrl.HORIZON)


def dictionary(z):
    """Generic trigonometric and polynomial vocabulary, two free outputs."""
    q, r, v, w, u = np.moveaxis(z, -1, 0)
    s = np.sin(r)
    core = np.stack([u, v, w, np.sin(q), s, np.sin(q+r), s*v*v, s*v*w, s*w*w], axis=-1)
    more = np.stack([u*np.cos(q), v*np.cos(q), w*np.cos(q), v*v, v*w, w*w,
                     np.sin(2*q), np.sin(2*r), np.sin(2*q+r), np.sin(q+2*r)*np.cos(q),
                     u*s, v*w*np.sin(q)], axis=-1)
    return (np.concatenate([core, np.cos(r)[..., None]*core, more], axis=-1),
            np.cos(np.stack([q, r, q+r], axis=-1))**2)


def polynomial(z):
    return np.concatenate([z, np.stack([z[..., i]*z[..., j]*z[..., k]
                                        for i, j, k in CUBIC], axis=-1)], axis=-1)


def expected_law(params):
    """Expand the simulator for evaluation only. Coefficients in dictionary order."""
    p, f, g = params.T
    h = .12*(.325+p)
    a = .16*(1/3+.65+p)
    d = .09*(.65/3+p)
    z = np.zeros(len(params))
    distal = 9.81*.3*(.325+p)
    s = np.stack([1+z, -f, z, 9.81*.4*(1.15+p), z, distal, z, 2*h, h])
    t = np.stack([z, z, -g, z, z, distal, -h, z, z])
    coeff = np.zeros((len(p), len(TERMS), 2))
    coeff[:, :9, 0] = ((s-t)/a).T
    coeff[:, :9, 1] = (((a+d)*t-d*s)/(a*d)).T
    coeff[:, 9:18, 0] = (-h*t/(a*d)).T
    coeff[:, 9:18, 1] = (h*(2*t-s)/(a*d)).T
    return coeff, np.column_stack([z, -h*h/(a*d), z])


def acceleration(params, inputs):
    x, u = inputs[..., :4], inputs[..., 4]
    nxt = step(params[:, None], LENGTHS, x, u)
    return (nxt[..., 2:]-x[..., 2:])/DT


def _samples(params, rng, count, region):
    z = rng.uniform(-1., 1., (len(params), count, 5))*[np.pi, 2.3, 3., 3., 3.]
    if region != 'train':
        z[..., 4] = np.sign(z[..., 4])*rng.uniform(3.25, 5., z.shape[:2])
        if region == 'folded':
            z[..., 1] = np.sign(z[..., 1])*rng.uniform(2.45, np.pi, z.shape[:2])
        return z
    nxt = step(params[:, None], LENGTHS, z[..., :4], z[..., 4])
    z[..., :4] += rng.normal(size=nxt.shape)*ctrl.NOISE
    nxt += rng.normal(size=nxt.shape)*ctrl.NOISE
    return z, (nxt[..., 2:]-z[..., 2:4])/DT


def _refit(gram, rhs, mask):
    """Batched restricted least squares with one mask per output."""
    m = mask.swapaxes(-1, -2)
    g = gram[:, None, None]*m[..., :, None]*m[..., None, :]
    b = rhs.swapaxes(-1, -2)*m
    return np.linalg.solve(g+1.e-6*np.eye(m.shape[-1]), b[..., None])[..., 0].swapaxes(-1, -2)


def _predict(x, h, w, d):
    return (x@w)/(1.+(h@d[..., None]))


def discover(train, valid, rank):
    """No payload, length or simulator entries enter any unprivileged regression."""
    z, y = train
    x, h = dictionary(z)
    v, target = valid
    a, b = dictionary(v)
    xt = x.swapaxes(1, 2)
    gram = xt@x
    # Minimize ||X W - y - c*(h_j y)|| for each possible denominator.
    # Residualizing against X first eliminates W, leaving one scalar fit.
    hy = (h[:, :, :, None]*y[:, :, None, :]).reshape(len(z), len(z[0]), -1)
    inputs = np.concatenate([y, hy], axis=2)
    w = np.linalg.solve(gram+1.e-6*np.eye(x.shape[2]), xt@inputs)
    resid = inputs-x@w
    r = resid[:, :, 2:].reshape(len(z), len(z[0]), 3, 2)
    c = -(r*resid[:, :, None, :2]).sum((1, 3))/np.maximum((r*r).sum((1, 3)), 1.e-8)
    d = np.zeros((len(z), 4, 3))
    d[:, 1:] = np.clip(c, -.85, .85)[:, :, None]*np.eye(3)
    yscaled = y[:, None]*(1+h[:, None]@d[..., None])
    rhs = xt[:, None]@yscaled
    dense = np.linalg.solve(gram[:, None]+1.e-6*np.eye(x.shape[2]), rhs)
    impact = abs(dense)*np.sqrt((x*x).mean(1))[:, None, :, None]
    mask = (impact[:, :, None] >= CUTS[None, None, :, None, None]).reshape(
        len(z), 4*len(CUTS), len(TERMS), 2)
    law = _refit(gram, rhs.repeat(len(CUTS), axis=1), mask)
    divisor = d.repeat(len(CUTS), axis=1)
    pred = _predict(a[:, None], b[:, None], law, divisor)
    scores = rank(np.clip(pred.reshape(len(z), len(mask[0]), -1), -900, 900),
                  np.clip(target.reshape(len(z), -1), -900, 900))
    adjusted = scores + mask.sum((2, 3))*int(round(2.*4096**2))
    select = np.stack([adjusted.argmin(1), scores[:, ::len(CUTS)].argmin(1)*len(CUTS),
                       adjusted[:, :len(CUTS)].argmin(1)], axis=1)
    idx = np.arange(len(z))[:, None]
    bank = {k: (w, num) for k, w, num in zip(WORLD[:3], law[idx, select].swapaxes(0, 1),
                                               divisor[idx, select].swapaxes(0, 1))}
    cubic = polynomial(z)
    t = cubic.swapaxes(1, 2)
    bank['cubic'] = (np.linalg.solve(t@cubic+.01*np.eye(cubic.shape[-1]), t@y), None)
    return bank, (gram, rhs[:, 2], d[:, 2])


def _forecast(base, n, rank, guard, trace):
    params = draw(base, n)
    train = _samples(params, stream(base, 51001), 512, 'train')
    valid = _samples(params, stream(base, 51002), 128, 'train')
    bank, (gram, rhs, fitted) = discover(train, valid, rank)
    guard()
    true_w, true_d = expected_law(params)
    # This privileged control knows the true term indices and which angle matters.
    support = _refit(gram, rhs[:, None], (true_w != 0.)[:, None])[:, 0]
    bank.update(support=(support, fitted), oracle=(true_w, true_d))
    forecasts = {}
    for j, region in enumerate(('forecast', 'folded')):
        z = _samples(params, stream(base, 51003+j), 64, region)
        forecasts[region] = (z, None)
    still = z.copy()
    still[..., 2:] = 0.
    fast = z.copy()
    fast[..., 4] = 0.
    forecasts.update(gravity=(still, None), motor=(z, fast), velocity=(fast, still))
    rows = {k: {} for k in GROUPS['051']}
    for key, (first, second) in forecasts.items():
        guard()
        truth = acceleration(params, first)
        if second is not None:
            truth -= acceleration(params, second)
        x, h = dictionary(first)
        poly = polynomial(first)
        if second is not None:
            x2, h2 = dictionary(second)
            poly -= polynomial(second)
        for name, (w, d) in bank.items():
            if name == 'cubic':
                pred = poly@w
            else:
                pred = _predict(x, h, w, d)
                if second is not None:
                    pred -= _predict(x2, h2, w, d)
            # Require BOTH acceleration channels to pass independently.
            ok = ((pred-truth)**2).mean(1) <= .10**2*(truth**2).mean(1)
            rows[key][name] = _count(ok.all(1))
    for name in WORLD[:3]:
        w, d = bank[name]
        rows['denominator'][name] = _count(abs(d-true_d).max(1) <= .05)
        rows['terms'][name] = _count(((w != 0.) == (true_w != 0.)).all((1, 2)))
        rows['recall'][name] = _count(((w != 0.) & (true_w != 0.)).sum((1, 2)) >=
                                       .90*(true_w != 0.).sum((1, 2)))
        rows['decoys'][name] = _count(((w != 0.) & (true_w == 0.)).sum((1, 2)) == 0)
    w, d = bank['sparse']
    if trace is not None:
        trace.update(truth=params.tolist(), law=w.tolist(), denominator=d.tolist(),
                     expected=true_w.tolist(), expected_denominator=true_d.tolist(),
                     terms=list(TERMS))
    return rows, dict(study='051', terms=list(TERMS), law=w[0].tolist(),
                      denominator=d[0].tolist(), train=512, validation=128)


def run(study, base, n, rank, guard, trace=None):
    if study not in STUDIES or n < 16 or n % 16:
        raise ValueError('Expected 051 to 053 and a positive multiple of 16')
    guard()
    if study == '051':
        return _forecast(base, n, rank, guard, trace)
    return _balance(study, base, n, rank, guard, trace)
