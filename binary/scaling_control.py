"""060. Identify a family of equations on source geometries, then commit to first swings."""
from base64 import b64encode

import numpy as np

from glide_experiment import _count
from glide_scene import stream
import free_fit as ff
from free_control import DOWN, SENSOR, acceleration
import free_plan as planner
from living_control import TOTAL, attempt, score
import scaling_data as data
import scaling_fit as learner


# The runner uses 16 slots for its standard fixture. A block is one independent
# family with 8 target bodies, 7 comparisons per target and one attempt in each.
SLOTS = 16
METHODS = ('learned', 'fixed_term', 'nearest', 'affine', 'shuffled', 'nominal', 'oracle')
SPLITS = {'inside': slice(0, 2), 'longer': slice(2, 4), 'shorter': slice(4, 6),
          'mixed': slice(6, 8), 'outside': slice(2, 8)}
GROUPS = {'060': {'exponents': ('learned', 'shuffled'),
                  **dict.fromkeys(('settle', *SPLITS, 'entry', 'balanced', 'overspeed',
                                   'feasible', 'response', 'forecast'), METHODS),
                  'source_speed': ('explore',)}}


def comparisons(study):
    return data.TARGET*len(METHODS)*TOTAL*len(planner.TORQUES)//SLOTS


def frozen_term(law, reference):
    """Ablation only. Keep the fitted family at its nominal value in one cell."""
    w = law.weights.copy()
    w[2, 0] = reference.weights[2, 0]
    return ff.Law(w, law.index, law.factor)


def transfer(source, fits, targets, permutation):
    """The only information about each new arm here is its pair of lengths."""
    if (len(source) != data.SOURCE or len(fits) != len(source)
            or not np.array_equal(np.sort(permutation), np.arange(len(source)))):
        raise ValueError('Invalid source pool or shuffle')
    model = learner.fit(source, fits)
    shuffled = learner.fit(source[permutation], fits)
    reference = model.predict(source[-1])
    candidates = {k: [] for k in METHODS[:-1]}
    for pair in targets:
        law = model.predict(pair)
        nearest = np.linalg.norm(np.log(source/pair), axis=1).argmin()
        candidates['learned'].append(law)
        candidates['fixed_term'].append(frozen_term(law, reference))
        candidates['nearest'].append(fits[nearest])
        candidates['affine'].append(model.linear(pair))
        candidates['shuffled'].append(shuffled.predict(pair))
        candidates['nominal'].append(fits[-1])
    return candidates, model, shuffled


def solutions(laws, seed, guard):
    """Solve once per distinct equation, sharing the optimizer initialization."""
    cache = {}
    def solve(law):
        guard()
        if law not in cache:
            cache[law] = planner.plan(law, seed, guard)
        return cache[law]
    return {k: [solve(law) for law in bank] for k, bank in laws.items()}


def first_try(params, targets, plans, noise, rank, guard):
    """No probing, refitting, retries, or selection between policies during flight."""
    if tuple(plans) != METHODS or any(len(bank) != data.TARGET for bank in plans.values()):
        raise ValueError('Missing frozen plan')
    initial = np.tile(DOWN, (data.TARGET, 1))
    p = np.tile(params, (data.TARGET, 1))
    rods = np.broadcast_to(targets[:, None], (data.TARGET, TOTAL, 2))
    x, u = attempt(initial, list(plans.values()), p, rods, noise, rank, guard)
    if (not np.isfinite(x).all() or not np.isin(u, planner.TORQUES).all()
            or not (x[:, :, 0] == DOWN).all()):
        raise ValueError('Invalid execution')
    return x, u


def powers(model):
    # Only the evaluator knows which term and exponents were hypothesized in 059.
    value = model.powers[2, 0]
    return value.tolist() if np.isfinite(value).all() else None


def discovered(value):
    return value is not None and bool(np.max(abs(np.asarray(value)-[-2., 0.])) <= .1)


def diagnostics(laws, base):
    """Counterfactual checks after all scored flights, including actual torque response."""
    z = stream(base, 60008).uniform(-1., 1., (data.TARGET, 128, 5))*[np.pi, np.pi, 10., 10., 5.]
    grid = np.zeros((33, 2, 5))
    grid[:, :, 1] = np.linspace(0., np.pi, len(grid))[:, None]
    grid[:, :, 4] = [-1., 1.]
    predictions, response = [], []
    for key in METHODS:
        predictions.append([law(x) for law, x in zip(laws[key], z, strict=True)])
        response.append([np.diff(law(grid)[:, :, 0], axis=1)[:, 0]/2 for law in laws[key]])
    y, torque = np.asarray(predictions), np.asarray(response)
    if not np.isfinite(y).all() or not np.isfinite(torque).all():
        raise ValueError('Non-finite forecast')
    good = ((y-y[-1])**2).mean(2) <= .10**2*(y[-1]**2).mean(1)
    worst = np.max(abs(torque/torque[-1]-1.), axis=2)
    return good.all(2), worst


def pack(path, commands):
    """Store measured motion for a paired replay without a second attempt."""
    q = path[:, :2]
    pose = np.rint(np.arctan2(np.sin(q), np.cos(q))*10000).astype('<i2')
    act = np.rint(commands*4).astype('i1')
    return dict(angles=b64encode(pose.tobytes()).decode(),
                motor=b64encode(act.tobytes()).decode())


def run(study, base, n, rank, guard, trace=None):
    if study != '060' or n != SLOTS:
        raise ValueError('060 expects one complete family per block')
    params, source, targets = data.split(base)
    fits, fast = data.observe(base, params, source, guard)
    order = stream(base, 60005).permutation(data.SOURCE)
    laws, model, shuffled = transfer(source, fits, targets, order)
    seed = int(stream(base, 60006).integers(2**31))
    plans = solutions(laws, seed, guard)
    # Privileged control is isolated. It cannot inform any learned plan.
    laws['oracle'] = [acceleration(params, lengths) for lengths in targets]
    plans.update(solutions({'oracle': laws['oracle']}, seed, guard))
    noise = stream(base, 60007).normal(size=(data.TARGET, TOTAL, 4))*SENSOR
    x, u = first_try(params, targets, plans, noise, rank, guard)
    measured = [score(path) for path in x]
    rows = {key: np.array([m[key] for m in measured])
            for key in ('settle', 'entry', 'balanced', 'overspeed')}
    rows.update({key: rows['settle'][:, subset] for key, subset in SPLITS.items()})
    rows['feasible'] = [[s['feasible'] for s in plans[k]] for k in METHODS]
    rows['forecast'], errors = diagnostics(laws, base)
    rows['response'] = errors <= .02
    exponents = [powers(m) for m in (model, shuffled)]
    rows['exponents'] = [[discovered(value)] for value in exponents]
    rows['source_speed'] = [fast]
    totals = {g: {method: _count(bits) for method, bits in zip(methods, rows[g], strict=True)}
              for g, methods in GROUPS[study].items()}
    evidence = dict(base=base, powers=exponents, targets=targets.tolist(),
                    torque_error=errors[0].tolist(),
                    settled={k: v.tolist() for k, v in zip(METHODS, rows['settle'])})
    result = dict(study=study, base=base, seed=seed, family=model.export(), evidence=evidence,
                  source=source.tolist(), source_steps=data.STEPS, target_probes=0,
                  flight=dict(dt=planner.DT, methods=list(METHODS[:2]),
                              tapes=[[pack(z, a) for z, a in zip(paths, actions)]
                                     for paths, actions in zip(x[:2], u[:2])]))
    if trace is not None:
        trace.update(evidence=evidence, fast=fast.tolist(), scores=totals)
    return totals, result
