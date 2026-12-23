"""044. Balance a vertically mounted two-link pendulum with one shoulder motor."""
import numpy as np

from glide_experiment import _count
from glide_scene import stream
from trio_arm import terms, inverse, NOMINAL, DT


TICKS, KICK_AT = 200, 100
TORQUES = np.linspace(-5., 5., 41)
HORIZON, PRICE = 120, .02
FALL, SETTLE = .35, .08
NOISE = np.array([.002, .002, .02, .02])
DOWN = np.array([np.pi, 0., 0., 0.])
CAL = np.repeat([2., -2., 1., -2., 0., 2., -1., 2., 0., -2.], 8)
ACTIVE = ('learned', 'nominal', 'swapped', 'oracle')
POLICIES = ACTIVE+('passive',)
GROUPS = {'044': {k: POLICIES for k in ('balance', 'settle', 'clean', 'recovery',
                                        'same_clean', 'same_kick', 'changed_clean',
                                        'changed_kick', 'first_half')}}


def comparisons(study):
    return TICKS*len(ACTIVE)*len(TORQUES)


def gravity(p, q, r):
    """Angles are shoulder from upward vertical and elbow relative to first link."""
    distal = 9.81*.3*(.325+p)*np.sin(q+r)
    return 9.81*.4*(1.15+p)*np.sin(q)+distal, distal


def step(params, state, torque):
    """One step with gravity and a passive elbow. Velocity updates first."""
    p, f, g = np.moveaxis(params, -1, 0)
    q, r, v, w = np.moveaxis(state, -1, 0)
    a, b, d, m, l = terms(p, r, v, w)
    x, y = gravity(p, q, r)
    s, t = torque+x-f*v-m, y-g*w-l
    factor = DT/(a*d-b*b)
    v, w = v+factor*(d*s-b*t), w+factor*(a*t-b*s)
    return np.stack((q+DT*v, r+DT*w, v, w), axis=-1)


def calibrate(params, noise):
    """Reset hanging, apply a known shoulder-only torque program and add noise."""
    path = np.empty((len(params), len(CAL)+1, 4))
    path[:, 0] = DOWN
    for j, u in enumerate(CAL):
        path[:, j+1] = step(params, path[:, j], u)
    return path+noise


def fit(obs):
    """Fit cumulative impulses. The initial hanging state is known."""
    if obs.shape[1:] != (len(CAL)+1, 4):
        raise ValueError('Incomplete hanging calibration')
    reading = obs.copy()
    reading[:, 0] = DOWN
    states = reading[:, :-1]
    accel = np.diff(reading[:, :, 2:], axis=1)/DT

    def effort(params):
        grav = gravity(params[0], states[..., 0], states[..., 1])
        return inverse(states, accel, params)-np.stack(grav, axis=-1)

    bias = effort(np.zeros(3))
    x = np.stack([effort(v)-bias for v in np.eye(3)], axis=-1)
    y = np.stack((CAL, np.zeros_like(CAL)), axis=-1)-bias
    scale = np.array([.01, .004])
    x = (DT*x.cumsum(1)/scale[:, None]).reshape(len(obs), -1, 3)
    y = (DT*y.cumsum(1)/scale).reshape(len(obs), -1, 1)
    xt = x.swapaxes(1, 2)
    ridge = np.diag([4., 8., 20.])**2
    theta = np.linalg.solve(xt@x+ridge, xt@y+(ridge@NOMINAL)[:, None])
    return np.clip(theta[:, :, 0], [.02, .01, .005], [1., .60, .25])


def linear(params):
    """Jacobian at upright of the actual discrete step, with one input column."""
    p, f, g = params.T
    a, b, d, _, _ = terms(p, 0., 0., 0.)
    z = np.zeros_like(p)
    distal = 9.81*.3*(.325+p)
    s = np.stack((9.81*.4*(1.15+p)+distal, distal, -f, z, 1.+z), axis=-1)
    t = np.stack((distal, distal, z, -g, z), axis=-1)
    scale = DT/(a*d-b*b)
    m = np.broadcast_to(np.eye(4, 5), (len(p), 4, 5)).copy()
    m[:, 2] += scale[:, None]*(d[:, None]*s-b[:, None]*t)
    m[:, 3] += scale[:, None]*(a[:, None]*t-b[:, None]*s)
    m[:, :2] += DT*m[:, 2:]
    return m[:, :, :4], m[:, :, 4:]


def value(params):
    """Riccati cost for HORIZON-1 remaining unconstrained linearized steps."""
    a, b = linear(params)
    # Penalize both links' absolute angles and angular speeds.
    c = np.array([[1., 0., 0., 0.], [1., 1., 0., 0.],
                  [0., 0., 1., 0.], [0., 0., 1., 1.]])
    q = c.T@np.diag([30., 30., .4, .4])@c
    p = np.broadcast_to(q, a.shape)
    for _ in range(HORIZON-1):
        v = p@b
        p = q+a.swapaxes(1, 2)@(p-(v@v.swapaxes(1, 2))/(PRICE+b.swapaxes(1, 2)@v))@a
        p = (p+p.swapaxes(1, 2))*.5
    return a, b, p


def factors(params):
    a, b, p = value(params)
    root = np.linalg.cholesky(p).swapaxes(1, 2)
    return root@a, root@b


def choose(policy, sensed, rank):
    """Rank all first torques by predicted state cost to go plus effort."""
    a, b = policy
    control = np.empty((len(b), len(TORQUES), 5))
    control[:, :, :4] = b.swapaxes(1, 2)*TORQUES[None, :, None]
    control[:, :, 4] = np.sqrt(PRICE)*TORQUES
    goal = np.zeros((len(b), 5))
    goal[:, :4] = -(a@sensed[..., None])[:, :, 0]
    scale = np.maximum(1., np.maximum(abs(goal).max(1), abs(control).max((1, 2)))/800)
    costs = rank(control/scale[:, None, None], goal/scale[:, None])
    return TORQUES[costs.argmin(1)]


def tilt(state):
    return np.maximum(abs(state[..., 0]), abs(state[..., 0]+state[..., 1]))


def scenarios(base, n):
    rng = stream(base, 4410)
    prior = rng.uniform([.05, .10, .04], [.85, .46, .16], (n, 3))
    readings = calibrate(prior, rng.normal(size=(n, len(CAL)+1, 4))*NOISE)
    split = rng.permutation(n) % 4
    changed = split >= 2
    truth = prior.copy()
    truth[changed, 0] += np.where(prior[changed, 0] <= .45, .25, -.25)
    kick = rng.uniform(.20, .55, (n, 2))*rng.choice([-1, 1], (n, 2))*(split % 2)[:, None]
    start = rng.uniform(-1., 1., (n, 4))*[.05, .05, .12, .12]
    start[:, 1] -= start[:, 0]
    noise = rng.normal(size=(n, TICKS, 4))*NOISE
    return prior, truth, readings, changed, start, kick, noise


def run(study, base, n, rank, guard, trace=None):
    if study != '044' or n < 16 or n % 16:
        raise ValueError('Expected 044 with a positive multiple of 16')
    guard()
    prior, truth, readings, changed, start, kick, noise = scenarios(base, n)
    fit_params = fit(readings)
    models = np.stack((fit_params, np.broadcast_to(NOMINAL, truth.shape),
                       np.roll(fit_params, 1, axis=0), truth))
    policy = factors(models.reshape(-1, 3))
    states = np.empty((len(POLICIES), n, TICKS+1, 4))
    states[:, :, 0] = start
    actions = np.zeros((len(POLICIES), n, TICKS))
    live = np.ones((len(POLICIES), n), bool)
    for j in range(TICKS):
        if j % 20 == 0:
            guard()
        now = states[:, :, j]
        if j == KICK_AT:
            now[:, :, 2:] += kick*live[..., None]
        sensed = (now[:-1]+noise[:, j]).reshape(-1, 4)
        torque = choose(policy, sensed, rank).reshape(len(ACTIVE), n)
        actions[:-1, :, j] = np.where(live[:-1], torque, 0.)
        future = step(truth, now, actions[:, :, j])
        states[:, :, j+1] = np.where(live[..., None], future, now)
        live &= tilt(future) <= FALL
    held = (tilt(states[:, :, :KICK_AT+1]) <= FALL).all(2)
    settled = live & (tilt(states[:, :, -50:]) <= SETTLE).all(2)
    hit = np.any(kick != 0., axis=1)
    rows = dict(balance=live, settle=settled, clean=settled[:, ~hit],
                recovery=settled[:, hit], first_half=held,
                same_clean=settled[:, ~changed & ~hit], same_kick=settled[:, ~changed & hit],
                changed_clean=settled[:, changed & ~hit], changed_kick=settled[:, changed & hit])
    totals = {k: {name: _count(r) for name, r in zip(POLICIES, vals)} for k, vals in rows.items()}
    if trace is not None:
        def by_policy(arr):
            return {name: item.tolist() for name, item in zip(POLICIES, arr)}
        trace.update(paths=by_policy(states), actions=by_policy(actions), truth=truth.tolist(),
                     fit=fit_params.tolist(), calibration=prior.tolist(), kick=kick.tolist(),
                     changed=changed.tolist(), balanced=by_policy(live), settled=by_policy(settled))
    model = dict(study='044', dt=DT, horizon=HORIZON, price=PRICE,
                 parameters=fit_params[0].tolist(), torque_limit=float(TORQUES[-1]),
                 transition=policy[0][0].tolist(), response=policy[1][0, :, 0].tolist())
    return totals, model
