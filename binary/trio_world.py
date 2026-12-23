"""041–043. Learn which forecast to use from prior calibration episodes."""
from dataclasses import dataclass

import numpy as np

import batch_arm as arm
import batch_host as host
from glide_experiment import _count
from glide_scene import stream

STUDIES = ('041', '042', '043')
ARMS = {
    '041': ('combined', 'passive', 'decay', 'brief', 'fixed', 'physics', 'memory'),
    '042': ('route', 'physics', 'residual', 'average', 'raw_route', 'raw_residual'),
    '043': ('route', 'standalone', 'no_memory', 'physics', 'memory', 'residual',
            'average', 'raw_route', 'raw_residual'),
}
GROUPS = {
    '041': {k: ARMS['041'] for k in ('recognize', 'goal', 'precise', 'goal_return',
                                      'goal_changed', 'recall_return', 'recall_changed',
                                      'harm_changed')},
}
for _s in ('042', '043'):
    GROUPS[_s] = {k: ARMS[_s] for k in ('tight', 'ordinary', 'shift', 'endpoint',
                                       'shift_endpoint', 'choose', 'regret', 'catastrophe')}
    _gates = ('route', 'raw_route')
    GROUPS[_s].update(use_physics=_gates, use_residual=_gates,
                      residual_shift=_gates, residual_ordinary=_gates)
GROUPS['043'].update(use_memory=('route', 'standalone', 'raw_route'),
                     recall_return=('route', 'standalone', 'raw_route'),
                     recall_changed=('route', 'standalone', 'raw_route'),
                     tight_return=ARMS['043'], tight_changed=ARMS['043'])
CALIBRATION = 768
RELEASE = .15
FREE_STEPS = 24
TARGETS = 16


def comparisons(study):
    return len(ARMS[study]) * (len(arm.ACTIONS) if study == '041' else TARGETS*len(host.BRANCH))


def decay_error(coeff, passive):
    """RMS normalized 030 decay residual, using the known reset state."""
    b, c = coeff[:, 1:, None].transpose(1, 0, 2)
    r = 1-arm.DT*c
    q, v = passive.transpose(2, 0, 1)
    k = r*v*v+(c-arm.DT*b)*q*v+b*q*q
    return np.sqrt(np.mean((k/(b*RELEASE**2)-r**np.arange(1, q.shape[1]+1))**2, axis=1))


def _brief(base, n, part):
    rng = stream(base, part)
    p = rng.uniform(.1, 1.15, n)
    d = rng.uniform(.035, .27, n)
    old = arm.coefficients(p, d)
    memory = arm.fit(*arm.probe(old, base, part+1))
    group = rng.permutation(n) % 4
    changed = group < 2
    dp = rng.uniform(.04, .18, n)*np.where(p < .65, 1, -1)
    dd = rng.uniform(.04, .12, n)*np.where(d < .16, 1, -1)
    truth = arm.coefficients(p+(group == 0)*dp, d+changed*dd)
    cmd = np.full((n, 10), 2.625)
    y = arm._sense(truth, cmd, base, part+2)
    free = arm.simulate(truth, np.zeros(FREE_STEPS), [RELEASE, 0])[:, 1:]
    free += rng.normal(size=free.shape)*arm.NOISE
    return memory, y, cmd, free, truth, ~changed


def signature(memory, obs, cmd, free):
    def mse(pred, seen):
        return np.mean(((pred-seen)/arm.NOISE)**2, axis=(1, 2))
    probe = mse(arm.simulate(memory, cmd, [0., 0.])[:, 1:], obs[:, 1:])
    path = mse(arm.simulate(memory, np.zeros(FREE_STEPS), [RELEASE, 0.])[:, 1:], free)
    return dict(brief=probe, passive=path, decay=decay_error(memory, free))


def thresholds(features, returns, names):
    """Learn an intersection of upper bounds on one, two or three errors."""
    grids = [np.r_[np.quantile(features[k], np.arange(.1, 1., .05)), 1.e6] for k in names]
    cut = np.stack(np.meshgrid(*grids, indexing='ij'), axis=-1).reshape(-1, len(names))
    z = np.stack([features[k] for k in names], axis=1)
    accept = (z[:, None] <= cut).all(axis=-1)
    best = (accept == returns[:, None]).sum(axis=0).argmax()
    return dict(zip(names, cut[best].tolist()))


def accepts(features, rule):
    return np.logical_and.reduce([features[k] <= v for k, v in rule.items()])


def _memory_test(base, n, rank, guard, trace):
    memory, obs, cmd, free, _, returns = _brief(base, CALIBRATION, 11000)
    calibration = signature(memory, obs, cmd, free)
    rules = {name: thresholds(calibration, returns, keys) for name, keys in
             [('combined', ('brief', 'passive', 'decay')), ('passive', ('brief', 'passive')),
              ('decay', ('brief', 'decay')), ('brief', ('brief',))]}
    rules['fixed'] = {'brief': 1.60}
    memory, obs, cmd, free, truth, returns = _brief(base, n, 11010)
    z = signature(memory, obs, cmd, free)
    gates = {k: accepts(z, rule) for k, rule in rules.items()}
    gates.update(physics=np.zeros(n, bool), memory=np.ones(n, bool))
    physics = arm.fit(obs, cmd)
    rng = stream(base, 11020)
    target = rng.uniform(.12, .45, n)*rng.choice([-1, 1], n)
    outcomes = {}
    for k, gate in gates.items():
        guard()
        coeff = np.where(gate[:, None], memory, physics)
        outcomes[k] = arm._execute(coeff, truth, target, rank)[0]
    totals = {g: {} for g in GROUPS['041']}
    for k, gate in gates.items():
        hit = outcomes[k]['goal']
        for g, v in dict(recognize=gate == returns, goal=hit, precise=outcomes[k]['precise'],
                         goal_return=hit[returns], goal_changed=hit[~returns],
                         recall_return=gate[returns], recall_changed=gate[~returns],
                         harm_changed=(~hit & outcomes['physics']['goal'])[~returns]).items():
            totals[g][k] = _count(v)
    if trace is not None:
        trace.update(features=z, gates=gates, returns=returns, outcomes=outcomes)
    return totals, dict(study='041', base=base, calibration=CALIBRATION, rules=rules)


def _cases(base, n, part, calibration, memory):
    """Separate draws for calibration shoulders and entirely held-out extremes."""
    rng = stream(base, part)
    group = rng.permutation(n) % 4
    shift, returns = group >= 2, group % 2 == 0

    def sample():
        p = rng.uniform(.3, 1., n)
        lo, hi = ((.115, .30), (1., 1.185)) if calibration else ((.05, .115), (1.185, 1.25))
        outer = np.where(rng.random(n) < .5, rng.uniform(*lo, n), rng.uniform(*hi, n))
        return arm.coefficients(np.where(shift, outer, p), rng.uniform(.02, .30, n))

    old = sample()
    archive = None
    if memory:
        archive = np.mean([arm.fit(*arm.probe(old, base, part+j)) for j in range(1, 9)], axis=0)
    current = np.where(returns[:, None], old, sample())
    obs, cmd = arm.probe(current, base, part+9)
    truth = arm.simulate(current[:, None], host.BRANCH, [0., 0.])[:, :, -1, 0]
    return obs, cmd, archive, truth, shift, returns


def _views(obs, cmd, encoder):
    physics = arm.fit(obs, cmd)
    end = arm.simulate(physics[:, None], host.BRANCH, [0., 0.])[:, :, -1, 0]
    raw = np.broadcast_to(obs[:, 1:].reshape(len(obs), -1), (4, len(obs), 64))
    x = raw if encoder is None else np.concatenate((raw, host._latent(encoder, obs)), axis=-1)
    return dict(physics=end, residual=x), physics


def train_forecasters(base, guard=lambda: None, steps=host.STEPS):
    """Two readouts with the same ridge penalty and targets, only one has JEPA features."""
    x, cmd, y = host._panel(base, host.TRAIN, 8100, True)
    neural = host.train_host(base, x, y, True, guard, steps)
    return [(enc, host.fit_heads(_views(x, cmd, enc)[0], y[:, :, 0])) for enc in (neural, None)]


def forecasts(obs, cmd, archive=None, correction=None):
    """Input is the 031 probe. Return candidate predictions and observable context bins."""
    if obs.shape != (len(obs), 33, 2) or cmd.shape != (len(obs), 32):
        raise ValueError('Expected the standard 32-step probe')
    if not np.array_equal(cmd, np.broadcast_to(
            np.repeat([3.5, 3.5, 1.75, -3.5, -3.5, 0., 1.75, -1.75], 4), cmd.shape)):
        raise ValueError('Out-of-protocol torque history')
    views, coeff = _views(obs, cmd, None if correction is None else correction[0])
    pred = dict(physics=views['physics'])
    mass = 4/coeff[:, 0]-1/3
    # Split by the fitted load interval, never the true load.
    context = np.digitize(mass, [.30, 1.])
    bins = 3
    if correction is not None:
        pred['residual'] = host.predict(correction[1], views)['residual']
        disagreement = abs(pred['physics']-pred['residual']).max(1)
        context += bins*np.digitize(disagreement, [.005, .015])
        bins *= 3
    if archive is not None:
        pred['memory'] = arm.simulate(archive[:, None], host.BRANCH, [0., 0.])[:, :, -1, 0]
        delta = (arm.simulate(archive, cmd, [0., 0.])[:, 1:]-obs[:, 1:])/arm.NOISE
        context += bins*np.digitize(np.mean(delta**2, axis=(1, 2)), [1.4, 3.])
        bins *= 3
    return pred, context, bins


@dataclass
class Router:
    """One expert for all plans on an arm, selected before seeing any outcome."""
    names: tuple
    quality: np.ndarray

    @classmethod
    def fit(cls, panel, observed):
        pred, context, bins = panel
        scores = np.stack([(abs(y-observed) <= .005).mean(1) for y in pred.values()], axis=1)
        counts = np.bincount(context, minlength=bins)
        hits = np.zeros((bins, len(pred)))
        np.add.at(hits, context, scores)
        # A weak physics prior favors the fitted equations in unsupported contexts.
        prior = np.broadcast_to(scores.mean(0), hits.shape).copy()
        prior[:, 0] = 1.
        return cls(tuple(pred), (hits+4*prior)/(counts[:, None]+4))

    def predict(self, panel):
        pred, context, bins = panel
        if tuple(pred) != self.names or self.quality.shape != (bins, len(pred)):
            raise ValueError('Unexpected set of experts')
        rows = np.arange(len(context))
        winner = self.quality[context].argmax(1)
        choice = np.asarray(self.names)[winner]
        return np.stack(list(pred.values()), axis=1)[rows, winner], choice

    def export(self):
        return dict(experts=list(self.names), quality=self.quality.tolist())


def plan(pred, target, rank):
    """Plan a batch of desired terminal angles over the four 031 torque sequences."""
    pred = np.asarray(pred)
    target = np.asarray(target)
    if pred.shape != (len(pred), 4) or target.shape != (len(pred),):
        raise ValueError('Expected four predicted angles and one target per arm')
    return rank(pred[..., None], target[:, None]).argmin(1)


def _integrate(study, base, n, rank, guard, trace):
    neural, raw = train_forecasters(base, guard)
    integrated = study == '043'
    variants = dict(route=(integrated, neural), raw_route=(integrated, raw))
    if integrated:
        variants.update(standalone=(True, None), no_memory=(False, neural))
    obs, cmd, old, y, _, _ = _cases(base, CALIBRATION, 11200, True, integrated)
    observed = y+stream(base, 11210).normal(size=y.shape)*arm.NOISE[0]
    models = {}
    for k, (recall, correction) in variants.items():
        guard()
        models[k] = Router.fit(forecasts(obs, cmd, old if recall else None, correction), observed)
    obs, cmd, old, y, shift, returns = _cases(base, n, 11220, False, integrated)
    predictions, picks = {}, {}
    for k, (recall, correction) in variants.items():
        panel = forecasts(obs, cmd, old if recall else None, correction)
        predictions[k], picks[k] = models[k].predict(panel)
        if k == 'raw_route':
            predictions['raw_residual'] = panel[0]['residual']
        if k == 'route':
            predictions.update(panel[0])
            predictions['average'] = np.mean(list(panel[0].values()), axis=0)
    rng = stream(base, 11230)
    target = rng.uniform(.17, 1.05, (TARGETS, n))
    distance = abs(y[None]-target[..., None])
    best = distance.argmin(2)
    totals = {g: {} for g in GROUPS[study]}
    choices = {}
    for k, pred in predictions.items():
        guard()
        choice = np.stack([plan(pred, t, rank) for t in target])
        choices[k] = choice
        regret = np.take_along_axis(distance, choice[..., None], 2)[..., 0]-distance.min(2)
        error = abs(pred-y)
        tight = error <= .005
        for g, z in dict(tight=tight, ordinary=tight[~shift], shift=tight[shift],
                         endpoint=error <= .025, shift_endpoint=error[shift] <= .025,
                         choose=choice == best, regret=regret <= .005,
                         catastrophe=error > .05, tight_return=tight[returns],
                         tight_changed=tight[~returns]).items():
            if g in totals:
                totals[g][k] = _count(z)
    for g, source, mask in [('use_physics', 'physics', slice(None)),
                            ('use_residual', 'residual', slice(None)),
                            ('residual_shift', 'residual', shift),
                            ('residual_ordinary', 'residual', ~shift),
                            ('use_memory', 'memory', slice(None)),
                            ('recall_return', 'memory', returns),
                            ('recall_changed', 'memory', ~returns)]:
        if g in totals:
            totals[g] = {k: _count(picks[k][mask] == source) for k in GROUPS[study][g]}
    if trace is not None:
        trace.update(choices=choices, predictions=predictions, picks=picks, truth=y,
                     target=target, shift=shift, returns=returns)
    model = dict(base=base, study=study, calibration=CALIBRATION,
                 recipe=dict(train=host.TRAIN, steps=host.STEPS, spectral=True,
                             weights=int(sum(x.size for x in neural[0].params.values()))),
                 routers={k: v.export() for k, v in models.items()})
    return totals, model


def run(study, base, n, rank, guard, trace=None):
    if study not in STUDIES or n < 16 or n % 16:
        raise ValueError('Expected 041–043 and a positive multiple of 16 arms')
    guard()
    if study == '041':
        return _memory_test(base, n, rank, guard, trace)
    return _integrate(study, base, n, rank, guard, trace)
