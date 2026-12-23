"""019–020. Decide at an alarm whether to spend mission time on experiments.

The pilot only sees the original visual goal, its own commands and camera
observations. Only the training evaluator measures the benefit of a probe.
"""
from time import perf_counter

import numpy as np

import glide_plan as plan
import glide_scene as env
from glide_experiment import _count, _distance, discover
from patrol_model import Fleet, LIMIT, Pilot as PatrolPilot
from patrol_memory import SLOTS
import patrol_scene as scene


def context(fleet, info, action):
    """Alarm features after seeing the result of the action that caused it."""
    p = fleet.state['pos']
    error = _distance(p, info['predicted'])
    speed = np.linalg.norm(fleet.state['vel'], axis=1)
    gap = _distance(fleet.goal, p)
    remaining = np.full(len(p), (-fleet.tick % 32) / 32.)
    return np.column_stack((np.ones(len(p)), np.minimum(error, 3.) / 2,
                            np.minimum(speed, 4.) / 2, gap / 12, gap < 2.,
                            remaining, action == 0, fleet.bank._used[:, 1:].any(axis=1)))


def fit_policy(x, gain):
    """Predict the change in future occupancy from an intervention, using ridge."""
    x, gain = np.asarray(x, float), np.asarray(gain, float)
    if (x.ndim != 2 or x.shape[1] != 8 or not len(x) or gain.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isfinite(gain).all()):
        raise ValueError('Expected paired contexts and occupancy differences')
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0.
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ gain)
    return dict(weights=weights.tolist(), samples=len(x),
                frequency=float(np.mean(x @ weights > 0.)))


class Inquiry(Fleet):
    """A hybrid pilot may retrieve a fit while pursuing the current target."""

    def __init__(self, detector, weights, warm, strategies, moving_camera=False):
        self.strategies = np.asarray(strategies)
        aliases = np.where(np.isin(self.strategies, ('passive', 'adaptive')),
                           self.strategies, 'memory')
        super().__init__(detector, weights, warm, aliases, moving_camera)
        # Passive with memory uses the same 16-step window as passive, unless
        # the Bank recognizes a prior fit. Other pilots may opt into probes.
        self.auto[:] = np.isin(self.strategies, ('adaptive', 'memory'))

    def choose(self, torch=None, verify=False):
        if self.goal is None:
            raise ValueError('Expected a visual goal')
        s = self.state
        normal = plan.select(s['weights'], s['pos'], s['vel'], self.goal, torch, verify)
        probe = (self.age >= 0) & self.auto
        return np.where(probe, self.proposed, normal), probe

    def _revise(self, indices, recalled, committed):
        # A passive investigator only needs fits at the four-command checkpoints.
        use = self.auto[indices] | (self.age[indices] % 4 == 0)
        super()._revise(indices[use], recalled, committed)

    def decide(self, info, action, policy, draw):
        """Pick the experiment only *after* a surprise and before its first probe."""
        alarm = info['alarm']
        if not alarm.any():
            return
        chosen = alarm & (self.strategies == 'learned')
        if chosen.any():
            x = context(self, info, action)
            self.auto[chosen] = (x[chosen] @ policy['weights']) > 0.
        coin = alarm & (self.strategies == 'random')
        if coin.any():
            self.auto[coin] = draw[coin] < policy['frequency']


ARMS = {'019': ('hybrid', 'passive', 'memory', 'adaptive'),
        '020': ('learned', 'hybrid', 'memory', 'random')}
T = scene.LENGTH


def groups(study):
    metrics = ('changed', 'stable', 'free', 'forecast', 'last_three', 'recall',
               'wrong', 'reached')
    if study == '020':
        metrics += ('rapid', 'recurring')
    return dict.fromkeys(metrics, ARMS[study])


def contrasts(study):
    left, *others = ARMS[study]
    return {k: [(left, right) for right in others] for k in groups(study)}


def comparisons(study):
    # Each training twin also runs the exact planner, even when overridden.
    return (len(ARMS[study]) + (2 if study == '020' else 0))*T*625


def _world(study, base, n):
    if n <= 0 or n % 8:
        raise ValueError('Use a positive multiple of eight worlds')
    if study == '019':
        return scene.world('016', base, n)
    rapid = scene.world('015', base, n//2)
    recurring = scene.world('016', base+1, n//2)
    # Materialize the hidden schedule for evaluation only. The glider keeps
    # moving across changes. Pad the second bank to the common slot count.
    w = dict(base=base)
    for k in ('stable', 'event', 'regimes', 'goals', 'goal_images', 'warm', 'bg'):
        w[k] = np.concatenate((rapid[k], recurring[k]))
    w['old'] = {k: np.concatenate((a, recurring['old'][k])) for k, a in rapid['old'].items()}
    w['start'] = tuple(np.concatenate(pair) for pair in zip(rapid['start'], recurring['start']))
    w['bank'] = {k: np.concatenate((a, np.concatenate([recurring['bank'][k]]*2, axis=1)))
                 for k, a in rapid['bank'].items()}
    return w


def _fork(fleet, indices, pos, vel):
    """Copy the current episode into the second training branch at an alarm."""
    dst = indices + len(pos)//2
    for a in (pos, vel, *fleet.state.values(), fleet.previous, fleet.sigma,
              fleet.bank.weights, fleet.bank._used, fleet.bank._next):
        a[dst] = a[indices]
    # Inputs, goals, cameras and clocks are shared by construction.
    target = np.zeros(len(pos), bool)
    target[dst] = True
    fleet._begin(target)
    fleet.auto[dst] = True


def _targets(near, examples):
    """The response counts hits gained on the next 16 commands, including probes."""
    x, benefits = [], []
    difference = near[1].astype(int)-near[0].astype(int)
    for t, ids, contexts in examples:
        x.append(contexts)
        benefits.append(difference[ids, t+1:t+1+LIMIT].sum(axis=1))
    if not x:
        raise ValueError('No training alarms')
    return fit_policy(np.concatenate(x), np.concatenate(benefits))


def _metrics(study, w, log):
    changed = ~w['stable']
    event = w['event']
    last = event & (event[:, ::-1].cumsum(axis=1)[:, ::-1] <= 3)
    ids, starts = np.nonzero(last)
    times = starts[:, None]+np.arange(14)
    result = {k: {} for k in groups(study)}
    for j, name in enumerate(ARMS[study]):
        hit = log['near'][j]
        cells = dict(changed=hit[changed], stable=hit[~changed], free=~log['probe'][j, changed],
                     forecast=log['forecast'][j, changed], last_three=hit[ids[:, None], times],
                     recall=log['correct'][j, changed].any(1), wrong=log['wrong'][j, changed].any(1),
                     reached=hit[changed].reshape(-1, 4, 32).any(2))
        if study == '020':
            rapid = np.arange(len(hit)) < len(hit)//2
            cells.update(rapid=hit[changed & rapid], recurring=hit[changed & ~rapid])
        for key, cell in cells.items():
            result[key][name] = _count(cell)
    return result


def _mission(study, base, n, times, torch, verify, guard, policy=None, train=False, trace=None):
    arms = ('hybrid', 'hybrid') if train else ARMS[study]
    k = len(arms)

    def repeat(a):
        return np.concatenate([a]*k)

    w = _world(study, base, n)
    tick = perf_counter()
    prior = discover(base, w['old'], w['bg'], {}, guard)
    times['fit'] += perf_counter()-tick
    detector = {key: repeat(a) for key, a in prior['detector'].items()}
    fleet = Inquiry(detector, repeat(prior['weights']), repeat(w['warm']), np.repeat(arms, n))
    pos, vel = map(repeat, w['start'])
    log = {key: np.zeros((k, n, T), bool) for key in ('near', 'probe', 'forecast', 'correct', 'wrong')}
    tags = np.full((k*n, SLOTS), -1, int)
    tags[:, 0] = 0
    sample = int(np.flatnonzero(~w['stable'])[0])
    idx = sample+n*np.arange(k)
    if trace is not None:
        trace.update(arms=list(arms), index=sample, events=np.flatnonzero(w['event'][sample]).tolist(),
                     goals=w['goals'][sample].tolist(), rows=[])
    coins = env.stream(base, 2001).random((T, k*n))
    available = np.zeros(n, int)
    examples = []
    count = 0
    for t in range(T):
        guard()
        if t % 32 == 0:
            fleet.set_goal(repeat(w['goal_images'][:, t//32:t//32+1]))
        tick = perf_counter()
        a, probe = fleet.choose(torch, verify)
        times['planning'] += perf_counter()-tick
        count += len(a)*625
        physics = {key: repeat(v) for key, v in scene.motion(w, t).items()}
        pos, vel = env.step(physics, pos, vel, a)
        frames = np.concatenate([scene.render(w, t, p) for p in np.split(pos, k)])
        obs, seen, app = fleet.decode(frames)
        info = fleet.observe(a, obs[:, 0], seen[:, 0], app[:, 0])
        distance = _distance(pos, repeat(w['goals'][:, t//32]))
        log['near'][:, :, t] = (distance <= 1.).reshape(k, n)
        if train:
            # A twin can be reused once its entire future scoring window has
            # elapsed. Later alarms inside a window use ordinary pursuit again.
            fleet.auto[info['alarm']] = False
            ids = np.flatnonzero(info['alarm'][:n] & (t >= available) & (t+LIMIT < T))
            if len(ids):
                examples.append((t, ids, context(fleet, info, a)[ids]))
                _fork(fleet, ids, pos, vel)
                available[ids] = t+LIMIT
            continue
        if policy is not None:
            fleet.decide(info, a, policy, coins[t])
        # Regime tags are evaluator-only. They never enter the pilot or memory.
        truth = repeat(w['regimes'][:, t])
        slots = info['recalled']
        correct = (slots >= 0) & (tags[np.arange(k*n), slots.clip(min=0)] == truth)
        saved = info['saved']
        writes = np.flatnonzero(saved >= 0)
        tags[writes, saved[writes]] = truth[writes]
        error = _distance(info['predicted'], pos)
        for key, values in dict(probe=probe, forecast=error <= .25,
                                correct=correct, wrong=(slots >= 0) & ~correct).items():
            log[key][:, :, t] = values.reshape(k, n)
        if trace is not None:
            row = dict(regime=int(w['regimes'][sample, t]), visible=True)
            for key, a_ in dict(action=a, probe=probe, alarm=info['alarm'], recall=slots, save=saved,
                                position=pos, estimate=fleet.state['pos'], distance=distance,
                                error=error).items():
                row[key] = a_[idx].tolist()
            trace['rows'].append(row)
    if train:
        tick = perf_counter()
        learned = _targets(log['near'], examples)
        times['fit'] += perf_counter()-tick
        return None, learned, count
    model = dict(format='inquiry-flight-v1', pilot=fleet.export(sample), strategy=arms[0])
    if policy is not None:
        model['policy'] = policy
    return _metrics(study, w, log), model, count


def run(study, base, n, torch=None, verify=False, guard=lambda: None, *, trace=None):
    if study not in ARMS:
        raise ValueError('Expected study 019 or 020')
    start = perf_counter()
    times = dict(fit=0., planning=0.)
    policy, train_count = None, 0
    if study == '020':
        _, policy, train_count = _mission(study, base+10000, n, times, torch, verify, guard, train=True)
    totals, model, count = _mission(study, base, n, times, torch, verify, guard, policy, trace=trace)
    times['other'] = perf_counter()-start-times['fit']-times['planning']
    return totals, model, times, count+train_count


class Pilot(PatrolPilot):
    """Use a saved hybrid or learned policy on a fresh patrol in its camera view."""

    def __init__(self, obj, first_two, goal):
        if (not isinstance(obj, dict) or obj.get('format') != 'inquiry-flight-v1'
                or obj.get('strategy') not in ('hybrid', 'learned') or 'pilot' not in obj):
            raise ValueError('Expected inquiry-flight-v1')
        self.strategy = obj['strategy']
        self.policy = obj.get('policy')
        if self.strategy == 'learned':
            p = self.policy
            if (not isinstance(p, dict) or set(p) != {'weights', 'samples', 'frequency'}
                    or type(p['samples']) is not int or p['samples'] <= 0
                    or type(p['frequency']) not in (int, float) or not 0 <= p['frequency'] <= 1):
                raise ValueError('Expected a fitted policy')
            coef = np.asarray(p['weights'], float)
            if coef.shape != (8,) or not np.isfinite(coef).all():
                raise ValueError('Invalid probe policy')
            self.policy = dict(p, weights=coef.tolist())
        elif self.policy is not None:
            raise ValueError('Hybrid does not take a probe policy')
        super().__init__(obj['pilot'], first_two, goal)
        prior = self.actor
        self.actor = Inquiry(prior.detector, prior.state['weights'],
                             np.asarray(first_two)[None], [self.strategy])
        self.actor.bank = prior.bank
        self.set_goal(goal)

    def update(self, command, frame):
        f = self.actor
        xy, seen, app = f.decode(np.asarray(frame)[None, None])
        a = np.asarray([command])
        info = f.observe(a, xy[:, 0], seen[:, 0], app[:, 0])
        if self.policy is not None:
            f.decide(info, a, self.policy, None)
        return dict(alarm=bool(info['alarm'][0]), recalled=int(info['recalled'][0]),
                    position=f.state['pos'][0].copy())

    def export(self):
        obj = dict(format='inquiry-flight-v1', pilot=self.actor.export(), strategy=self.strategy)
        if self.policy is not None:
            obj['policy'] = dict(self.policy, weights=self.policy['weights'].copy())
        return obj
