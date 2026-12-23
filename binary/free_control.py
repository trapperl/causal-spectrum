"""057–058 evaluator. All simulator calls live outside the planner and learner."""
import numpy as np

import free_fit as fit
import free_plan as plan
import pend_discover as plant
from glide_experiment import _count
from glide_scene import stream


T, HOLD = plan.T, plan.HOLD
TOTAL, SHOVE = T+HOLD, T//2
DOWN = np.array([np.pi, 0., 0., 0.])
TRAIN, VALID = 2048, 256
NEW_TRAIN, NEW_VALID = 128, 32
REPEATS = 4
SENSOR = np.array([.002, .002, .02, .02])
SPEED_LIMIT, FALL, SETTLE = 25., .35, .08
# The first member of each tuple defines the paired contrasts.
ACTIVE = {'057': ('learned', 'coarse', 'swapped', 'oracle'),
          '058': ('refit', 'frozen', 'fresh', 'swapped', 'oracle')}
METHODS = {s: names+('open', 'no_hold', 'passive') for s, names in ACTIVE.items()}
GROUPS = {s: dict.fromkeys(('entry', 'capture', 'balance', 'settle', 'clean', 'hit',
                           'overspeed', 'any_success', 'repeatable'), names)
          for s, names in METHODS.items()}
GROUPS['058'].update(dict.fromkeys(('longer', 'shorter'), METHODS['058']))
for key, columns in ACTIVE.items():
    GROUPS[key].update(dict.fromkeys(('feasible', 'forecast', 'fast'), columns))


def comparisons(study):
    return (TOTAL*len(ACTIVE[study])+HOLD)*len(plan.TORQUES)


def observations(params, lengths, rng, n=TRAIN+VALID, precision=20.):
    """Unordered one-step interventions, no consecutive states or action programs."""
    z = rng.uniform(-1., 1., (len(params), n, 5))*[np.pi, np.pi, 10., 10., 5.]
    nxt = plant.step(params[:, None], lengths[:, None], z[..., :4], z[..., 4])
    # The identification bench has 20 times lower sensor std than live feedback.
    z[..., :4] += rng.normal(size=nxt.shape)*SENSOR/precision
    nxt += rng.normal(size=nxt.shape)*SENSOR/precision
    return z, (nxt[..., 2:]-z[..., 2:4])/plant.DT


def discover(data, split=TRAIN):
    return fit.fit(tuple(a[:, :split] for a in data), tuple(a[:, split:] for a in data))


def update(models, data):
    return [fit.refit(m, (x, y)) for m, x, y in zip(models, *data, strict=True)]


def acceleration(params, lengths):
    """Privileged comparator only. No equations, body labels or simulator in fit/plan."""
    def oracle(z):
        nxt = plant.step(params, lengths, z[..., :4], z[..., 4])
        return (nxt[..., 2:]-z[..., 2:4])/plant.DT
    return oracle


def train(study, base, params, lengths, guard):
    """Learn and plan before drawing evaluation disturbances or seeing any rollout."""
    old = np.broadcast_to(plant.LENGTHS, lengths.shape)
    source_data = observations(params, old, stream(base, 57001))
    source = discover(source_data)
    guard()
    if study == '057':
        coarse = observations(params, old, stream(base, 57001), precision=1.)
        laws = dict(learned=source, coarse=discover(coarse))
    else:
        new = observations(params, lengths, stream(base, 58001), NEW_TRAIN+NEW_VALID)
        # After selecting terms, give both candidates the same 160-pair refit.
        target = discover(new, NEW_TRAIN)
        laws = dict(refit=update(source, new), frozen=source, fresh=update(target, new))
    guard()
    seed = int(stream(base, 57002).integers(2**31))
    def solve(models):
        return [plan.plan(m, seed, guard=guard) for m in models]
    bank = {k: solve(models) for k, models in laws.items()}
    first = ACTIVE[study][0]
    # Swap entire fitted policies, without showing the planner any new systems.
    laws['swapped'] = laws[first][1:]+laws[first][:1]
    bank['swapped'] = bank[first][1:]+bank[first][:1]
    laws['oracle'] = [acceleration(p, l) for p, l in zip(params, lengths)]
    bank['oracle'] = solve(laws['oracle'])
    return laws, bank, seed


def check_predictions(laws, base):
    """New inputs to each already frozen model. The oracle has no measurement noise."""
    rng = stream(base, 57003)
    rows = {}
    for name in ('forecast', 'fast'):
        x = rng.uniform(-1., 1., (len(laws['oracle']), 128, 5))*[np.pi, np.pi, 10., 10., 5.]
        if name == 'fast':
            x[..., 2:4] += np.where(x[..., 2:4] < 0, -10., 10.)
        truth = np.array([m(z) for m, z in zip(laws['oracle'], x)])
        rows[name] = {}
        for k, models in laws.items():
            pred = np.array([m(z) for m, z in zip(models, x)])
            ok = ((pred-truth)**2).mean(1) <= .10**2*(truth**2).mean(1)
            rows[name][k] = _count(ok.all(1))
    return rows


def tilt(z):
    a = np.stack([z[..., 0], z[..., 0]+z[..., 1]], axis=-1)
    return np.max(np.abs(np.arctan2(np.sin(a), np.cos(a))), axis=-1)


def speed(z):
    return np.maximum(np.abs(z[..., 2:]).max(-1), np.abs(z[..., 2:].sum(-1)))


def execute(study, base, params, lengths, longer, bank, rank, guard, trace=None):
    """Simulate all policies in parallel. One attempt per trial, even for infeasible plans."""
    keys, active = METHODS[study], ACTIVE[study]
    a, b = len(active), len(keys)
    ids = np.arange(len(params)).repeat(REPEATS)
    n = len(ids)
    body, rods = params[ids], lengths[ids]
    rng = stream(base, 57004)
    hit = np.arange(n) % REPEATS >= REPEATS//2
    kick = rng.uniform(.2, .55, (n, 2))*rng.choice([-1, 1], (n, 2))*hit[:, None]
    noise = rng.normal(size=(TOTAL, n, 4))*SENSOR
    # The open-loop launch uses the same fitted plan and the same feedback at handoff.
    plans = [bank[k][i] for k in active for i in ids]
    launch = plan.stack(plans)
    hold = plan.stack(plans+plans[:n])
    fixed = np.array([p['torque'] for p in plans[:n]])
    if not np.isfinite(fixed).all():
        raise ValueError('Non-finite planned torque')
    fixed = np.clip(np.rint(fixed*4)/4, -5., 5.)
    state = np.empty((b, n, TOTAL+1, 4))
    state[:, :, 0] = DOWN
    action = np.zeros((b, n, TOTAL))
    live = np.ones((b, n), bool)
    stop = np.full((b, n), TOTAL+1)
    overspeed = np.zeros_like(live)
    for j in range(TOTAL):
        if j % 20 == 0:
            guard()
        now = state[:, :, j]
        if j == SHOVE:
            now[..., 2:] += kick*live[..., None]
            overspeed |= live & (speed(now) > SPEED_LIMIT)
            stop[live & overspeed] = j
            live &= ~overspeed
        commanded = action[:, :, j]
        count = a+(j >= T)
        sensed = (now[:count]+noise[j]).reshape(-1, 4)
        commanded[:count] = plan.choose(launch if j < T else hold, sensed, j, rank).reshape(count, n)
        if j < T:
            commanded[a] = fixed[:, j]
            commanded[a+1] = commanded[0]
        commanded[~live] = 0.
        nxt = plant.step(body, rods, now, commanded)
        state[:, :, j+1] = np.where(live[..., None], nxt, now)
        overspeed |= live & (speed(nxt) > SPEED_LIMIT)
        fail = overspeed | ((j+1 >= T) & (tilt(nxt) > FALL))
        stop[live & fail] = j+1
        live &= ~fail
    if not np.isfinite(state).all() or not np.isin(action, plan.TORQUES).all():
        raise ValueError('Invalid simulator data')
    settled = live & (tilt(state[:, :, -50:]).max(-1) <= SETTLE)
    counts = settled.reshape(b, -1, REPEATS).sum(2)
    rows = dict(entry=stop > T, capture=stop > T+20, balance=live, settle=settled,
                clean=settled[:, ~hit], hit=settled[:, hit], overspeed=overspeed,
                any_success=counts > 0, repeatable=counts >= 3)
    if study == '058':
        rows.update(longer=settled[:, longer[ids]], shorter=settled[:, ~longer[ids]])
    if trace is not None:
        def record(x):
            return {k: v.tolist() for k, v in zip(keys, x)}
        trace.update(paths=record(state), actions=record(action), kick=kick.tolist(),
                     balanced=record(live), settled=record(settled), overspeed=record(overspeed),
                     stop=record(stop), truth=body.tolist(), lengths=rods.tolist(), system=ids.tolist(),
                     reference=[bank[active[0]][i]['path'].tolist() for i in range(len(params))])
    return {g: {k: _count(v) for k, v in zip(keys, x)} for g, x in rows.items()}


def run(study, base, n, rank, guard, trace=None):
    if study not in ACTIVE or n < 16 or n % 16:
        raise ValueError('Expected 057 or 058 with a positive multiple of 16 trials')
    m = n//REPEATS
    params = plant.draw(base, m)
    rng = stream(base, 58002)
    longer = rng.permutation(m) % 2 == 1
    lengths = np.tile(plant.LENGTHS, (m, 1))
    if study == '058':
        lengths *= 1 + rng.uniform(.15, .30, (m, 2))*np.where(longer[:, None], 1., -1.)
    guard()
    laws, bank, seed = train(study, base, params, lengths, guard)
    rows = check_predictions(laws, base)
    rows['feasible'] = {k: _count([p['feasible'] for p in plans]) for k, plans in bank.items()}
    rows.update(execute(study, base, params, lengths, longer, bank, rank, guard, trace))
    primary = ACTIVE[study][0]
    p = bank[primary][0]
    model = dict(study=study, base=base, primary=primary, seed=seed, train=TRAIN, validation=VALID,
                 equation=laws[primary][0].export(), launch_ticks=T, hold_ticks=HOLD,
                 path=p['path'].tolist(), torque=p['torque'].tolist(),
                 gain=p['gain'].tolist(), bias=p['bias'].tolist(), residual=float(p['residual']),
                 feasible=bool(p['feasible']))
    if study == '058':
        model['target_budget'] = [NEW_TRAIN, NEW_VALID]
        model['original_equation'] = laws['frozen'][0].export()
    return rows, model
