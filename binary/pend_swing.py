"""048–050. Swing up a one-motor double pendulum from rest, then hold."""
import json
from pathlib import Path

import numpy as np

import trio_balance as rig
from trio_arm import inverse, DT, NOMINAL
from glide_experiment import _count
from glide_scene import stream


T = 140
BANK = Path(__file__).with_name('pend_paths.json')


def commands(angles, params):
    """Required torques for the velocity-first integrator. Endpoints have zero velocity."""
    state = np.vstack([rig.DOWN[:2], rig.DOWN[:2], angles, np.zeros((2, 2))])
    velocity = np.diff(state, axis=0)/DT
    z = np.column_stack([state[1:-1], velocity[:-1]])
    a = np.diff(velocity, axis=0)/DT
    return inverse(z, a, params)-np.stack(rig.gravity(params[0], *z[:, :2].T), axis=-1), velocity[1:]


def collocate(params, init, bound):
    """Offline only. Damped Gauss-Newton with continuation and local derivatives."""
    x = init.copy()
    n = len(x)
    def residual(z, scale):
        u, v = commands(z, params)
        excess = u[:, 0]-np.clip(u[:, 0], -bound, bound)
        return np.column_stack([u[:, 0]*.04, v[:, 0]*.01, v.sum(axis=1)*.01,
                                scale*excess, 3*scale*u[:, 1]])
    # One variable affects rows i through i+2, so differentiate every third at once.
    j = np.zeros((n+2, 5, n, 2))
    idx = np.arange(n)
    damp = 1.
    for scale, steps in [(1., 50), (10., 40), (200., 24), (1.e4, 12), (1.e6, 6)]:
        for _ in range(steps):
            y = residual(x, scale)
            for axis in range(2):
                for k in range(3):
                    trial = x.copy()
                    trial[k::3, axis] += 1e-7
                    dy = (residual(trial, scale)-y)*1.e7
                    i = idx[k::3]
                    for d in range(3):
                        j[i+d, :, i, axis] = dy[i+d]
            jac = j.reshape(-1, 2*n)
            h = jac.T@jac
            g = jac.T@y.ravel()
            for _ in range(10):
                move = np.linalg.solve(h+np.eye(2*n)*damp*scale**2, g).reshape(n, 2)
                cost = residual(x-move, scale)
                if np.sum(cost**2) < np.sum(y**2):
                    x -= move
                    damp = max(1.e-4, damp*.5)
                    break
                damp *= 4.
            if np.max(abs(move)) < 1.e-10:
                break
        damp = min(1., damp)
    return x


def initial(ticks, amp, freq, width):
    t = np.arange(1, ticks-1)*DT
    s = np.clip((t[-1]-t)/width, 0., 1.)
    lin = s*s*(3-2*s)
    return np.stack((np.pi*lin+amp*np.sin(t*freq)*np.minimum(t, 1)*lin,
                     np.zeros(len(t))), axis=1)


def prepare():
    """Rebuild the demonstration from the nominal arm. Never called inside a job."""
    x = collocate(NOMINAL, initial(T, 1.5, 5., .7), 4.7)
    # Finish by projecting onto the zero elbow torque constraints.
    for _ in range(4):
        y = commands(x, NOMINAL)[0][:, 1]
        j = np.zeros((T, T-2, 2))
        for k in range(3):
            for d in range(2):
                z = x.copy()
                z[k::3, d] += 1e-7
                dy = (commands(z, NOMINAL)[0][:, 1]-y)*1.e7
                a = np.arange(k, T-2, 3)
                for u in range(3):
                    j[a+u, a, d] = dy[a+u]
        jac = j.reshape(T, -1)
        x -= (jac.T@np.linalg.solve(jac@jac.T, y)).reshape(-1,2)
    required, velocity = commands(x, NOMINAL)
    path = np.column_stack([np.vstack([rig.DOWN[:2], x, [0., 0.], [0., 0.]]),
                            np.vstack([[0., 0.], velocity])])
    if abs(required[:, 1]).max() > 1.e-8 or abs(required[:, 0]).max() > 5:
        raise ValueError('Reference is not feasible')
    return dict(states=path.tolist(), torques=required[:, 0].tolist())


def reference():
    data = json.loads(BANK.read_text())
    return np.asarray(data['states']), np.asarray(data['torques'])


HOLD = 100
KICK_AT = T//2
LIBRARY = 16
SPEED_LIMIT = 25.
PROBE = np.array([.003, .003, .015, .015, .06])
STUDIES = ('048', '049', '050')
METHODS = {'048': ('track', 'open', 'shuffle', 'direct', 'passive'),
           '049': ('library', 'nominal', 'swapped', 'fit', 'oracle'),
           '050': ('library', 'nominal', 'open', 'no_hold', 'fit', 'oracle')}
GROUPS = {s: dict.fromkeys(('reach', 'entry', 'capture', 'balance', 'settle', 'overspeed'),
                          methods) for s, methods in METHODS.items()}
GROUPS['050'].update(dict.fromkeys(('clean', 'kicked', 'entry_kicked'), METHODS['050']))


def comparisons(study):
    # One nearest-neighbor query in 049/050. Count only decisions used by each policy.
    launch = {'048': 2, '049': 5, '050': 4}[study]
    hold = {'048': 4, '049': 5, '050': 5}[study]
    return (LIBRARY if study != '048' else 0) + (T*launch+HOLD*hold)*len(rig.TORQUES)


def probe_training(params, path, u):
    """The simulator supplies only state transitions and calibration traces to the learner."""
    nominal_u = np.r_[u, 0.]
    def observe(d):
        return rig.step(params[:, None], path+d[:4], nominal_u+d[4])
    mid = observe(np.zeros(5))
    twins = [(observe(d), observe(-d)) for d in np.diag(PROBE)]
    return mid, twins


def estimate(observations, path):
    """Estimate a local change in state per change in each input using reset pairs."""
    mid, twins = observations
    jac = np.stack([(plus-minus)/(2*eps) for (plus, minus), eps in zip(twins, PROBE)], axis=-1)
    return jac[:, :, :, :4], jac[:, :, :, 4:], mid[:, :-1]-path[1:]


def hold_value(a, b):
    """Same objective as 044, operating on identified transitions."""
    c = np.array([[1., 0., 0., 0.], [1., 1., 0., 0.],
                  [0., 0., 1., 0.], [0., 0., 1., 1.]])
    q = c.T@np.diag([30., 30., .4, .4])@c
    p = np.broadcast_to(q, a.shape)
    for _ in range(rig.HORIZON-1):
        v = p@b
        p = q+a.swapaxes(1, 2)@(p-(v@v.swapaxes(1, 2))/(rig.PRICE+b.swapaxes(1, 2)@v))@a
        p = (p+p.swapaxes(1, 2))*.5
    root = np.linalg.cholesky(p).swapaxes(1, 2)
    return p, root@a, root@b


def controllers(dynamics, u):
    """Time-varying affine feedback and the terminal upright controller."""
    a, b, c = dynamics
    p, fa, fb = hold_value(a[:, T], b[:, T])
    h = np.zeros((len(a), 4, 1))
    q = np.diag([8., 8., .2, .2])
    action = np.empty((len(a), T, 5))
    for j in reversed(range(T)):
        A, B, C = a[:, j], b[:, j], c[:, j, :, None]
        linear = p@C+h
        pb = p@B
        den = .035 + pb.swapaxes(1, 2)@B
        t = A.swapaxes(1, 2)@pb
        bias = B.swapaxes(1, 2)@linear
        action[:, j, :4] = (-t/den)[:, :, 0]
        action[:, j, 4] = u[j]-(bias/den)[:, 0, 0]
        p = q+A.swapaxes(1, 2)@p@A-(t/den)@t.swapaxes(1, 2)
        p = (p+p.swapaxes(1, 2))*.5
        h = A.swapaxes(1, 2)@linear-t*bias/den
    return action, fa, fb


def bank_id(bank, obs, rank):
    """Lookup using the same 80 noisy, hanging calibration steps as 044."""
    def features(x):
        return (x[:, 1:]*[10.,10.,1.,1.]).reshape(len(x), -1)
    library = np.broadcast_to(features(bank), (len(obs), len(bank), 320))
    return rank(library, features(obs)).argmin(1)


def draw(rng, n):
    return rng.uniform([.05, .10, .04], [.85, .46, .16], size=(n, 3))


def local_policy(observations, path, u):
    return controllers(estimate(observations, path), u)


def retrieve(training_probes, training_obs, query_obs, path, u, rank):
    """All inputs are observation arrays and a demonstration. No physical labels."""
    idx = bank_id(training_obs, query_obs, rank)
    learned = local_policy(training_probes, path, u)
    return tuple(x[idx] for x in learned)


def train(study, base, truth, path, u, rank):
    n = len(truth)
    fixed = local_policy(probe_training(NOMINAL[None], path, u), path, u)
    nominal = tuple(np.repeat(x, n, axis=0) for x in fixed)
    if study == '048':
        return dict(track=nominal)
    training = draw(stream(base, 4810), LIBRARY)
    bank = rig.calibrate(training, np.zeros((LIBRARY, len(rig.CAL)+1, 4)))
    obs = rig.calibrate(truth, stream(base, 4811).normal(size=(n, len(rig.CAL)+1, 4))*rig.NOISE)
    probes = probe_training(training, path, u)
    library = retrieve(probes, bank, obs, path, u, rank)
    # Use the known simulator family only to build the explicit-fit and oracle controls.
    controls = local_policy(probe_training(np.vstack([rig.fit(obs), truth]), path, u), path, u)
    return dict(library=library, nominal=nominal,
                swapped=tuple(np.roll(x, 1, axis=0) for x in library),
                fit=tuple(x[:n] for x in controls), oracle=tuple(x[n:] for x in controls))


def wrap(x):
    return (x+np.pi)%(2*np.pi)-np.pi


def error(z, reference=0.):
    out = z-reference
    out[..., :2] = wrap(out[..., :2])
    return out


def tilt(z):
    q, r = z[..., 0], z[..., 1]
    return np.maximum(abs(wrap(q)), abs(wrap(q+r)))


def choose_launch(feedback, delta, rank):
    desired = np.clip((feedback[:, :4]*delta).sum(1)+feedback[:, 4], -5., 5.)
    grid = np.broadcast_to(rig.TORQUES[None, :, None], (len(delta), len(rig.TORQUES), 1))
    return rig.TORQUES[rank(grid, desired[:, None]).argmin(1)]


def speed(state):
    return np.maximum(abs(state[..., 2:]).max(-1), abs(state[..., 2:].sum(-1)))


def run(study, base, n, rank, guard, trace=None):
    if study not in STUDIES or type(n) is not int or n < 16 or n%16:
        raise ValueError('Expected 048–050 with a multiple of 16 systems')
    guard()
    path, u = reference()
    rng = stream(base, 4820)
    truth = draw(rng, n)
    bank = train(study, base, truth, path, u, rank)
    guard()
    main = METHODS[study][0]
    methods = METHODS[study]
    noisy = rng.normal(size=(T+HOLD, n, 4))*rig.NOISE
    kicked = (rng.permutation(n)%2 == 1) & (study == '050')
    kick = rng.uniform(.2, .55, (n, 2))*rng.choice([-1, 1], (n, 2))*kicked[:, None]
    active = [m for m in methods if m in bank]
    holds = [m for m in methods if m not in ('passive', 'no_hold')]
    feedback = np.concatenate([bank[m][0] for m in active])
    hold = tuple(np.concatenate([bank.get(m, bank[main])[i] for m in holds]) for i in (1, 2))
    launch_ids = [methods.index(m) for m in active]
    hold_ids = [methods.index(m) for m in holds]
    controls = np.zeros((len(methods), n, T+HOLD))
    launch = np.rint(u*4)/4
    if 'open' in methods:
        controls[methods.index('open'), :, :T] = launch
    if study == '048':
        controls[methods.index('shuffle'), :, :T] = np.stack([rng.permutation(launch) for _ in range(n)])
    states = np.empty((len(methods), n, T+HOLD+1, 4))
    states[:, :, 0] = rig.DOWN
    live = np.ones((len(methods), n), bool)
    speed_stop = np.zeros_like(live)
    valid = np.empty_like(states[..., 0], dtype=bool)
    valid[:, :, 0] = True
    for j in range(T+HOLD):
        if j%20 == 0:
            guard()
        now = states[:, :, j]
        if j == KICK_AT:
            now[:, :, 2:] += kick*live[..., None]
            speed_stop |= live & (speed(now) > SPEED_LIMIT)
            live &= ~speed_stop
            valid[:, :, j] = live
        sensed = now+noisy[j]
        if j < T:
            diff = error(sensed[launch_ids].reshape(-1, 4), path[j])
            choice = choose_launch(feedback[:, j], diff, rank)
            controls[launch_ids, :, j] = choice.reshape(-1, n)
            if study == '048':
                direct = methods.index('direct')
                controls[direct, :, j] = rig.choose(bank[main][1:], error(sensed[direct]), rank)
            if 'no_hold' in methods:
                controls[methods.index('no_hold'), :, j] = controls[0, :, j]
        else:
            choice = rig.choose(hold, error(sensed[hold_ids].reshape(-1, 4)), rank)
            controls[hold_ids, :, j] = choice.reshape(-1, n)
        controls[:, :, j] *= live
        future = rig.step(truth, now, controls[:, :, j])
        speed_stop |= live & (speed(future) > SPEED_LIMIT)
        states[:, :, j+1] = np.where(live[..., None], future, now)
        live &= ~speed_stop
        if j+1 >= T:
            live &= tilt(future) <= rig.FALL
        valid[:, :, j+1] = live
    angles = tilt(states)
    entry = valid[:, :, T]
    capture = valid[:, :, T+20]
    settle = live & (angles[:, :, -50:].max(-1) <= rig.SETTLE)
    rows = dict(reach=((angles[:, :, :T+1] <= rig.FALL) & valid[:, :, :T+1]).any(-1),
                entry=entry, capture=capture, balance=live, settle=settle, overspeed=speed_stop)
    if study == '050':
        rows.update(clean=settle[:, ~kicked], kicked=settle[:, kicked], entry_kicked=entry[:, kicked])
    totals = {k: {m: _count(row) for m, row in zip(methods, vals)} for k, vals in rows.items()}
    if trace is not None:
        def record(values):
            return {m: v.tolist() for m, v in zip(methods, values)}
        trace.update(paths=record(states), actions=record(controls), truth=truth.tolist(),
                     kick=kick.tolist(), balanced=record(live), settled=record(settle),
                     overspeed=record(speed_stop))
    model = dict(study=study, base=base, primary=main, launch_ticks=T, hold_ticks=HOLD,
                 feedback=bank[main][0][0].tolist(), terminal_a=bank[main][1][0].tolist(),
                 terminal_b=bank[main][2][0].tolist())
    return totals, model
