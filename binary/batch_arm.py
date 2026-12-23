"""028, 032, 033. Identify, remember and control a simulated single-link arm."""
from itertools import product

import numpy as np

from glide_experiment import _count
from glide_scene import stream


DT = .02
NOISE = np.array([.002, .04])
DUR = 7
ACTIONS = np.repeat(np.array(list(product(np.arange(-2, 3)*1.75, repeat=4))), DUR, axis=1)


def coefficients(payload, drag):
    """1 kg uniform rod of length 0.5 m, point payload in kg, hinge drag in Nm s."""
    inertia = (.3333333333333333 + payload)*.25
    return np.stack([1/inertia, 9.81*.5*(.5+payload)/inertia, drag/inertia], axis=-1)


NOMINAL = coefficients(.65, .16)


def physics(base, n, part=0):
    rng = stream(base, 70000+part)
    return coefficients(rng.uniform(.05, 1.25, n), rng.uniform(.02, .30, n))


def simulate(coeff, commands, start):
    """Semi-implicit integration. Initial state is included in the returned path."""
    coeff, commands, start = (np.asarray(x, float) for x in (coeff, commands, start))
    if coeff.shape[-1:] != (3,) or start.shape[-1:] != (2,) or commands.ndim == 0:
        raise ValueError('Expected (...,3) coefficients, (...,steps) commands and (...,2) start')
    shape = np.broadcast_shapes(coeff.shape[:-1], commands.shape[:-1], start.shape[:-1])
    path = np.empty((*shape, commands.shape[-1]+1, 2))
    path[..., 0, :] = start
    a, b, c = np.moveaxis(coeff, -1, 0)
    q, w = np.moveaxis(start, -1, 0)
    for j, u in enumerate(np.moveaxis(commands, -1, 0)):
        w = w+DT*(a*u-b*np.sin(q)-c*w)
        q = q+DT*w
        path[..., j+1, 0], path[..., j+1, 1] = q, w
    return path


def _sense(coeff, u, base, part):
    path = simulate(coeff, u, np.zeros(2))
    return path+stream(base, 80000+part).normal(size=path.shape)*NOISE


def probe(coeff, base, part=0):
    u = np.repeat([3.5, 3.5, 1.75, -3.5, -3.5, 0., 1.75, -1.75], 4)
    commands = np.broadcast_to(u, (*coeff.shape[:-1], len(u)))
    return _sense(coeff, commands, base, part), commands


def fit(obs, commands):
    """Estimate the acceleration law from noisy integrals with a broad ridge prior."""
    obs, commands = np.asarray(obs), np.asarray(commands)
    if (commands.ndim < 1 or commands.shape[-1] < 4
            or obs.shape != (*commands.shape[:-1], commands.shape[-1]+1, 2)):
        raise ValueError('Expected one more sensor state than commands')
    q, w = np.moveaxis(obs, -1, 0)
    x = np.stack((commands, -np.sin(q[..., :-1]), -w[..., :-1]), axis=-1)
    design = DT*x.cumsum(axis=-2)
    # Probes are reset to zero velocity. Do not subtract the initial sensor noise.
    z = design.transpose((*range(design.ndim-2), -1, -2))
    ridge = np.diag((NOISE[1]/np.array([3., 6., 1.5]))**2)
    rhs = z @ w[..., 1:, None] + (ridge @ NOMINAL)[:, None]
    estimate = np.linalg.solve(z @ design + ridge, rhs)[..., 0]
    return np.clip(estimate, [2., 16., 0.], [12., 32., 4.])


STUDIES = ('028', '032', '033')
ARMS = {'028': ('learned', 'nominal', 'no_drag', 'swapped', 'oracle'),
        '032': ('gate', 'cold', 'forced', 'nominal', 'oracle'),
        '033': ('adaptive', 'always', 'never', 'random', 'repeat')}
_METRICS = ('goal', 'precise', 'stable', 'forecast', 'large_miss')
GROUPS = {s: {k: arms for k in _METRICS} for s, arms in ARMS.items()}
for _s in ('032', '033'):
    for _kind in ('return', 'changed'):
        for _m in ('goal', 'forecast', 'large_miss'):
            GROUPS[_s][_m+'_'+_kind] = ARMS[_s]
        if _s == '032':
            GROUPS[_s]['use_'+_kind] = ('gate', 'forced')
            GROUPS[_s]['harm_'+_kind] = ('gate', 'forced')
        else:
            GROUPS[_s]['extra_'+_kind] = ARMS[_s]
            GROUPS[_s]['utility_'+_kind] = ARMS[_s]
GROUPS['033'].update(extra=ARMS['033'], utility=ARMS['033'])


def comparisons(study):
    return len(ACTIONS)*len(ARMS[study])


def _library(base, n):
    """Each query gets its own four previously measured load and friction regimes."""
    rng = stream(base, 90010)
    payload = np.array([.10, .38, .72, 1.12])+rng.uniform(-.04, .04, (n, 4))
    drag = rng.uniform(.025, .07, (n, 4))
    drag = np.where(rng.random((n, 4)) < .5, drag, .32-drag)
    prior = coefficients(payload, drag)
    # Prepare prior before drawing the query. Only the fitted parameters persist.
    bank = fit(*probe(prior, base, 503))
    idx = rng.integers(0, 4, n)
    p, d = (a[np.arange(n), idx] for a in (payload, drag))
    changed = rng.permutation(n) < n//2
    delta = rng.uniform(.035, .20, n)*np.where(p < .65, 1., -1.)
    truth = coefficients(np.where(changed, p+delta, p), np.where(changed, .32-d, d))
    return bank, truth, np.where(changed, 'changed', 'return')


def _recall(bank, y, u):
    """Nearest signature of a motor probe. Decline if normalized residual is large."""
    curves = simulate(bank, u[:, None], np.zeros(2))
    delta = (curves[..., 1:, :]-y[:, None, 1:, :])/NOISE
    cost = (delta**2).mean(axis=(-2, -1))
    j = cost.argmin(axis=1)
    best = bank[np.arange(len(bank)), j]
    use = cost.min(axis=1) <= 1.60
    cold = fit(y, u)
    return np.where(use[:, None], best, cold), use, best, cold


def _budget(bank, y, u, base):
    """Fix who gets a second probe before obtaining any second observation."""
    first, accepted, forced, cold = _recall(bank, y, u)
    request = ~accepted
    control = stream(base, 90011).permutation(request)
    extra = dict(adaptive=request, always=np.ones(len(y), bool), never=np.zeros(len(y), bool),
                 random=control, repeat=request)
    return first, forced, cold, extra


def _policies(study, base, n):
    nominal = np.broadcast_to(NOMINAL, (n, 3))
    if study == '028':
        truth = physics(base, n, 501)
        learned = fit(*probe(truth, base, 501))
        models = dict(learned=learned, nominal=nominal, no_drag=learned*[1., 1., 0.],
                      swapped=np.roll(learned, 1, axis=0), oracle=truth)
        return truth, np.full(n, 'fresh'), models, {}, None
    bank, truth, kind = _library(base, n)
    u = np.full((n, 10), 2.625)
    y = _sense(truth, u, base, 504)
    first, forced, cold, extra = _budget(bank, y, u, base)
    if study == '032':
        models = dict(gate=first, cold=cold, forced=forced, nominal=nominal, oracle=truth)
        return truth, kind, models, extra, bank
    # Simulate both possible second observations for paired counterfactuals.
    # Each policy can only use its own masked rows.
    rich = fit(*probe(truth, base, 505))
    repeated = _recall(bank, (y+_sense(truth, u, base, 506))*.5, u)[0]
    models = {a: np.where(mask[:, None], repeated if a == 'repeat' else rich, first)
              for a, mask in extra.items()}
    return truth, kind, models, extra, bank


def _endpoints(coeff):
    """Memory-light version of simulate over all 625 possible pulse sequences."""
    a, b, c = coeff.T[:, :, None]
    q = w = 0.
    for u in ACTIONS.T:
        w = w+DT*(a*u-b*np.sin(q)-c*w)
        q = q+DT*w
    return np.stack((q, .1*w), axis=-1)


def _execute(model, truth, target, rank):
    goals = np.stack((target, np.zeros_like(target)), axis=-1)
    choice = rank(_endpoints(model), goals).argmin(1)
    commands = ACTIONS[choice]
    actual = simulate(truth, commands, np.zeros(2))
    estimated = simulate(model, commands, np.zeros(2))
    error = abs(actual[:, -1, 0]-target)
    speed = abs(actual[:, -1, 1])
    outcome = dict(goal=(error <= .04) & (speed <= .35),
                   precise=(error <= .02) & (speed <= .175),
                   stable=speed <= .35, large_miss=(error > .15) | (speed > 1.0))
    return outcome, commands, actual, estimated


def _point(i, model, hit, u, actual, pred):
    return dict(coeff=model[i].tolist(), hit=bool(hit[i]), commands=u[i].tolist(),
                actual=actual[i, :, 0].tolist(), predicted=pred[i, :, 0].tolist(),
                actual_speed=float(actual[i, -1, 1]))


def _metrics(study, kind, outcomes, extra):
    masks = {'': np.ones(len(kind), bool)}
    if study != '028':
        masks.update(_return=kind == 'return', _changed=kind == 'changed')
    result = {}
    for suffix, mask in masks.items():
        for k in _METRICS:
            if k+suffix in GROUPS[study]:
                result[k+suffix] = {a: _count(o[k][mask]) for a, o in outcomes.items()}
        if study == '032' and suffix:
            uses = dict(gate=~extra['adaptive'], forced=np.ones(len(kind), bool))
            result['use'+suffix] = {a: _count(v[mask]) for a, v in uses.items()}
            result['harm'+suffix] = {
                a: _count((v & outcomes['cold']['goal'] & ~outcomes[a]['goal'])[mask])
                for a, v in uses.items()}
        if study == '033':
            result['extra'+suffix] = {a: _count(v[mask]) for a, v in extra.items()}
            # Utility = one point for skipping the extra probe, five for success.
            result['utility'+suffix] = {
                a: dict(correct=int(5*outcomes[a]['goal'][mask].sum()+(~v[mask]).sum()),
                        n=int(6*mask.sum())) for a, v in extra.items()}
    return result


def run(study, base, n, rank, guard, trace=None):
    if study not in STUDIES or n < 2 or n % 2:
        raise ValueError('Expected an arm study with even sample count')
    guard()
    truth, kind, models, extra, bank = _policies(study, base, n)
    rng = stream(base, 90012)
    target = rng.uniform(.12, .45, n)*rng.choice([-1, 1], n)
    probe_count = (1+extra['adaptive'].astype(int) if study == '033' else np.ones(n, int))
    # The audit torques are continuous and never enter fitting or selection.
    audit = np.repeat(rng.uniform(-3.5, 3.5, (n, 16, 4)), DUR, axis=-1)
    audited = simulate(truth[:, None], audit, np.zeros(2))[..., -1, 0]
    worlds = [dict(kind=str(kind[i]), target=float(target[i]), observations=int(probe_count[i]),
                   arms={}) for i in range(n if trace is not None else 1)]
    outcomes = {}
    for name, coeff in models.items():
        guard()
        scores, commands, actual, predicted = _execute(coeff, truth, target, rank)
        tested = simulate(coeff[:, None], audit, np.zeros(2))[..., -1, 0]
        scores['forecast'] = abs(tested-audited) <= .025
        outcomes[name] = scores
        for i, world in enumerate(worlds):
            world['arms'][name] = _point(i, coeff, scores['goal'], commands, actual, predicted)
    if trace is not None:
        trace['worlds'] = worlds
    model = dict(study=study, dt=DT, law='ddq = a*u - b*sin(q) - c*dq',
                 coefficients=models[ARMS[study][0]][0].tolist(), example=worlds[0],
                 memory=None if bank is None else bank[0].tolist())
    return _metrics(study, kind, outcomes, extra), model
