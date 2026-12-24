"""124. Use a finished first search to time one retry and test a second retention step."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import beam124 as beam
import shared_run
import trace124 as timing
import train124 as fit


prior, base = beam.prior, beam.base
previous, old = prior.previous, prior.old
ARMS = ('log', 'learned', 'outcome', 'fixed', 'one', 'same', 'two')
DEPTHS = prior.DEPTHS
MODEL = fit.FOLDER/'model.json'
TRAINING = '576ddcddf7ddfd448a05ff4d88cbf51ed144273672f3117e040b2bafcee280e1'


def load_model():
    meta = json.loads(MODEL.read_bytes())
    if (meta['source'] != TRAINING or meta['columns'] != list(timing.NAMES)
            or meta['ridge'] != timing.RIDGE or meta['scale'] != timing.SCALE
            or set(meta['weights']) != set(fit.TARGETS)
            or any(len(w) != len(timing.NAMES) or any(type(a) is not int or abs(a) >= 2**31 for a in w)
                   for w in meta['weights'].values())
            or any(type(meta['fixed'][str(d)]) is not int or
                   meta['fixed'][str(d)] not in beam.steps(d) for d in DEPTHS)):
        raise ValueError('Invalid retry model or training split')
    return dict(prior=prior.load_model(), weights=meta['weights'], fixed=meta['fixed'])


class Planner(prior.Planner):
    def __init__(self, graph, routes, start, model):
        super().__init__(graph, routes, start, None if model is None else model['prior'])
        self.retry = model

    def plan(self, goal, depth, policies=ARMS, *, force=False):
        """Compute log once. Force is for separate regression tasks only."""
        if not policies or not set(policies) <= set(ARMS):
            raise ValueError('Unknown policy')
        p = beam.search(self, goal, depth)
        plans = {'log': p}
        error = int(np.count_nonzero(p.prediction != goal))
        if not force and error == 0:
            return plans
        controls = [k for k in ARMS[1:3] if k in policies]
        if controls:
            plans.update(super().plan(goal, depth, controls))
        # No simulator state or generating word enters the timing decision.
        trace = p.confidence['trace']
        cache = {}
        for k in ARMS[3:]:
            if k not in policies:
                continue
            if k == 'fixed':
                step = self.retry['fixed'][str(depth)]
            else:
                weights = self.retry['weights']['one' if k == 'one' else 'two']
                step = timing.choose(weights, trace, error, depth)
            key = step, k in ('fixed', 'two')
            if key not in cache:
                cache[key] = beam.search(self, goal, depth, *key)
            plans[k] = cache[key]
        return plans

    def protected(self, goal, depth, retry='two'):
        """Select the lower predicted error. Preserve log on ties."""
        plans = self.plan(goal, depth, [retry])
        original = plans['log']
        if len(plans) == 1:
            return original, 1
        other = plans[retry]
        return (other if base.select(original, other, goal) else original), 2


def _task(planner, start, truth, field, word, depth):
    requested = word >> (32-depth)
    goal = old.horizons._execute(start, truth, field, requested, depth)
    plans = planner.plan(goal, depth)
    selected = {k: k if k in plans and base.select(plans['log'], plans[k], goal) else 'log'
                for k in ARMS[1:]}
    actual, scores = {}, {}
    for k, p in plans.items():
        if p.word not in actual:
            actual[p.word] = old.horizons._execute(start, truth, field, p.word, depth)
        scores[k] = p.score(actual[p.word], goal, requested)
    return dict(depth=depth, requested=requested, start=sha256(start).hexdigest(),
                goal=sha256(goal).hexdigest(), scores=scores, selected=selected)


def _trial(seed, group, graph, model):
    src, truth, field = previous._setting(seed, group)
    c = previous._calibrate(seed, group, graph, src, truth, field)
    maps, costs, pending, inquiry, _ = previous._models(
        graph, c, lambda b, x: previous.world.step(x, field, truth[b]))
    routes = maps['safe']
    start = previous.patches._scenes(seed, 124101, 1)[0]
    planner = Planner(graph, routes, start, model)
    word = int(np.random.default_rng([seed, 124102]).integers(1 << 32))
    tasks = [_task(planner, start, truth, field, word, d) for d in DEPTHS]
    correct = np.stack([previous.design.indices(law, field) for law in truth])
    wrong = routes != correct
    isolated = sum(int(a['site'] is not None)+int(a['source_site'] is not None) for a in c[3])
    return dict(seed=seed, group=group, routes=sha256(routes.astype('<i4').tobytes()).hexdigest(),
                wrong=int(wrong.sum()), false=int((wrong & ~pending['safe']).sum()),
                provisional=int(pending['safe'].sum()), questions=costs['safe'],
                measurements=shared_run.digest([c[3], inquiry]), boards=24+isolated+len(costs['safe']),
                grains=sum(a['grains'] for a in c[3])+sum(costs['safe']), tasks=tasks)


def _picked(task, name):
    return task['scores'][task['selected'].get(name, 'log')]


def _stats(tasks, name):
    chosen = [_picked(t, name) for t in tasks]
    original = [t['scores']['log'] for t in tasks]
    work = [s for t in tasks for k, s in t['scores'].items() if k == 'log' or k == name]
    return dict(goals=sum(s['reached'] for s in chosen), error=sum(s['error'] for s in chosen),
                gains=sum(a['reached'] and not b['reached'] for a, b in zip(chosen, original, strict=True)),
                losses=sum(b['reached'] and not a['reached'] for a, b in zip(chosen, original, strict=True)),
                retries=len(work)-len(tasks),
                updates=sum(s['transitions']+s['estimates'] for s in work),
                replaced=sum(t['selected'].get(name, 'log') != 'log' for t in tasks))


def _compare(worlds, name, depths, metric='reached'):
    diff = []
    for w in worlds:
        changes = [int(_picked(t, 'two')[metric])-int(_picked(t, name)[metric])
                   for t in w['tasks'] if t['depth'] in depths]
        diff.append(sum(changes)/len(changes))
    # Positive values always favor 124.
    values = np.array(diff)*(1 if metric == 'reached' else -1)
    return dict(**old.horizons.next_hidden._paired(values),
                wins=int((values > 0).sum()), losses=int((values < 0).sum()), ties=diff.count(0))


def _summary(worlds):
    stats = {str(d): {k: _stats([w['tasks'][j] for w in worlds], k) for k in ARMS}
             for j, d in enumerate(DEPTHS)}
    held = [w for w in worlds if w['group'] in beam.train.HOLDOUT]
    paired = {k: dict(long=_compare(worlds, k, DEPTHS[-2:]),
                      error_reduction=_compare(worlds, k, DEPTHS[-2:], 'error'),
                      withheld=_compare(held, k, DEPTHS[-2:]),
                      **{str(d): _compare(worlds, k, [d]) for d in DEPTHS}) for k in ARMS[:-1]}
    tasks = [t for w in worlds for t in w['tasks']]
    budget = True
    for t in tasks:
        d = t['depth']
        cap = sum(2*min(8, 2**i)*(d-i) for i in range(d))
        paid = t['scores']['log']['expected_error'] > 0
        budget &= set(t['scores']) == (set(ARMS) if paid else {'log'})
        budget &= all(s['transitions']+s['estimates'] == cap for s in t['scores'].values())
    decision = dict(budget=budget, maps=all(not w['wrong'] and not w['provisional'] for w in worlds),
                    forecasts=all(s['model_error'] == 0 for t in tasks for s in t['scores'].values()),
                    retained=all(s['two']['losses'] == 0 for s in stats.values()))
    for k in ARMS[:-1]:
        decision['gain_over_'+k] = paired[k]['long']['supported']
    decision['passed'] = all(decision.values())
    return stats, paired, decision


def _job(args):
    return _trial(*args)


def run(seed, pilot=False, *, replay=False):
    graph, model = previous.design.frozen(), load_model()
    old.fast120._backend()
    jobs = [(seed+i, group, graph, model)
            for i, group in enumerate(previous.GROUPS*(2 if pilot else 20))]
    executor = ProcessPoolExecutor if replay else ThreadPoolExecutor
    with executor(max_workers=5 if replay else 4) as pool:
        worlds = list(pool.map(_job, jobs))
    stats, paired, decision = _summary(worlds)
    deps = (beam, timing, fit, fit.source, prior, prior.gate, beam.train, beam.train.retention122,
            base, base.rank, base.train122, old, prior.beam, old.fast120, old.horizons,
            old.horizons.next_hidden, previous, previous.flow, previous.alt, previous.certify118,
            previous.old, previous.old.previous, previous.old.prior, previous.old.prior.repair,
            previous.old.measure, previous.old.prior.parity, previous.old.prior.harmonic,
            previous.old.components, previous.old.select, previous.old.coloring)
    sources = {**previous.old.prior.repair._sources(),
               **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in deps},
               'flow120.c': old.fast120.DIGEST, 'model122': sha256(base.MODEL.read_bytes()).hexdigest(),
               'model123': sha256(prior.MODEL.read_bytes()).hexdigest(),
               'model124': sha256(MODEL.read_bytes()).hexdigest(), 'training': TRAINING}
    return dict(seed=seed, pilot=pilot, sources=sources, worlds=worlds, digest=shared_run.digest(worlds),
                stats=stats, paired=paired, decision=decision)


def verify(r):
    if r != run(r['seed'], r['pilot'], replay=True):
        raise ValueError('Trace and protection record did not reproduce')
