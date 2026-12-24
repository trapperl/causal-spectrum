"""122. Load an independent ranker with an optional protected retry."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import ranker122 as rank
import scope_disagreement as old
import shared_run
import train122


previous, beam = old.previous, old.beam
DEPTHS = beam.DEPTHS
ARMS = ('log', 'floor', 'local', 'kept', 'learned')
MODEL = train122.ROOT/'122-retain'/'model.json'


def load_model():
    meta = json.loads(MODEL.read_bytes())
    if (meta['source'] != train122.SOURCE or meta['columns'] != list(rank.NAMES)
            or meta['depths'] != list(train122.DEPTHS) or meta['excluded'] != list(train122.HOLDOUT)):
        raise ValueError('Unexpected ranker or training split')
    return meta['arms']


def _encode(order):
    return ''.join('0123456789abcdef'[j] for j in order)


@dataclass
class Plan(beam.Plan):
    orders: list
    log_orders: list
    baseline: list
    confidence: dict

    def score(self, actual, goal, requested):
        result = super().score(actual, goal, requested)
        del result['kept']
        saved = cut = 0
        depth = len(self.kept)
        for t, (own, log) in enumerate(zip(self.kept, self.baseline, strict=True), 1):
            prefix = requested >> (depth-t)
            saved += prefix in own and prefix not in log
            cut += prefix not in own and prefix in log
        return dict(**result, orders=self.orders, log_orders=self.log_orders,
                    saved=saved, cut=cut, confidence=self.confidence)


def select(baseline, alternative, goal):
    """Choose only from forecasted boards, with ties going to the old plan."""
    return int((alternative.prediction != goal).sum()) < int((baseline.prediction != goal).sum())


class Planner(beam.Planner):
    def protected(self, goal, depth, retry='learned'):
        """Real sequential interface. A successful first forecast skips the second pass."""
        baseline = self.plan(goal, depth, ['log'])['log']
        if np.array_equal(baseline.prediction, goal):
            return baseline, 1
        alternate = self.plan(goal, depth, [retry])[retry]
        return (alternate if select(baseline, alternate, goal) else baseline), 2

    def plan(self, goal, depth, policies=ARMS):
        """Only identical board calculations are shared between the five comparisons."""
        work = beam.cost(beam.widths(depth, False))
        active = {k: np.array([0], dtype=int) for k in policies}
        hist = {k: np.zeros((1, len(rank.HISTORY))) for k in policies}
        plans = {k: Plan(0, None, [], work, [], [], [], {}) for k in policies}
        parents = np.zeros(1, dtype=np.int64)
        boards = self.start[None]
        for t in range(depth):
            children = np.concatenate([previous.flow._advance(self.tables[b], boards,
                                                               self.routes[b], b) for b in (0, 1)])
            words = np.concatenate((2*parents, 2*parents+1))
            left = depth-t-1
            if left:
                values = rank.measures(self.flow.project(children, left), children, goal, left)
                log = values[:, 0]
            else:
                log = (children != goal).sum((1, 2))
            for name, idx in active.items():
                raw = np.concatenate((idx, idx+len(parents)))
                order = np.argsort(words[raw])
                cand = raw[order]
                initial = np.argsort(log[cand], kind='stable')
                chosen = initial
                if name == 'log' and depth == 32 and t < 8 and self.model is not None:
                    # Read-only forecast on the old search. Never used for selection.
                    x, new = rank.features(values[cand], hist[name][order % len(idx)])
                    hist[name] = new[initial[:8]]
                    if t == 7:
                        sample = x[initial[:8]]
                        scores = {k: float(-rank.loss(self.model[k], sample, left).min())
                                  for k in ('learned', 'kept', 'local')}
                        scores['margin'] = float(log[cand[initial[7]]] - log[cand[initial[0]]])
                        plans[name].confidence.update(scores)
                if left and name == 'floor':
                    chosen = np.argsort(values[cand, 2], kind='stable')
                elif left and name != 'log':
                    x, new = rank.features(values[cand], hist[name][order % len(idx)])
                    if len(raw) > 8:
                        loss = rank.loss(self.model[name], x, left)
                        chosen = np.argsort(loss, kind='stable')
                    hist[name] = new[chosen[:8]]
                active[name] = cand[chosen[:8]]
                p = plans[name]
                p.orders.append(_encode(chosen))
                p.log_orders.append(_encode(initial))
                p.kept.append(words[active[name]].tolist())
                p.baseline.append(words[cand[initial[:8]]].tolist())
            if left:
                union = np.unique(np.concatenate(list(active.values())))
                boards, parents = children[union], words[union]
                active = {k: np.searchsorted(union, idx) for k, idx in active.items()}
        children.setflags(write=False)
        for name, p in plans.items():
            p.word = p.kept[-1][0]
            p.prediction = children[active[name][0]]
        return plans


def _task(planner, start, truth, field, word, depth):
    requested = word >> (32-depth)
    goal = old.horizons._execute(start, truth, field, requested, depth)
    plans = planner.plan(goal, depth)
    selected = {k: k if select(plans['log'], plans[k], goal) else 'log' for k in ARMS[1:]}
    outcomes, scores = {}, {}
    for name, p in plans.items():
        if p.word not in outcomes:
            outcomes[p.word] = old.horizons._execute(start, truth, field, p.word, depth)
        scores[name] = p.score(outcomes[p.word], goal, requested)
    return dict(depth=depth, requested=requested, start=sha256(start).hexdigest(),
                goal=sha256(goal).hexdigest(), scores=scores, selected=selected)


def _trial(seed, group, graph, model):
    src, truth, field = previous._setting(seed, group)
    c = previous._calibrate(seed, group, graph, src, truth, field)
    maps, costs, pending, inquiry, _ = previous._models(
        graph, c, lambda b, x: previous.world.step(x, field, truth[b]))
    routes = maps['safe']
    start = previous.patches._scenes(seed, 122101, 1)[0]
    planner = Planner(graph, routes, start, model)
    word = int(np.random.default_rng([seed, 122102]).integers(1 << 32))
    tasks = [_task(planner, start, truth, field, word, d) for d in DEPTHS]
    correct = np.stack([previous.design.indices(law, field) for law in truth])
    wrong = routes != correct
    isolated = sum(int(a['site'] is not None)+int(a['source_site'] is not None) for a in c[3])
    return dict(seed=seed, group=group, routes=sha256(routes.astype('<i4').tobytes()).hexdigest(),
                wrong=int(wrong.sum()), false=int((wrong & ~pending['safe']).sum()),
                provisional=int(pending['safe'].sum()), questions=costs['safe'],
                measurements=shared_run.digest([c[3], inquiry]), boards=24+isolated+len(costs['safe']),
                grains=sum(a['grains'] for a in c[3])+sum(costs['safe']), tasks=tasks)


def _pick(task, name):
    if name.startswith('retry_'):
        name = task['selected'][name[6:]]
    return task['scores'][name]


def _compare(worlds, a, b, depths):
    diff = []
    for w in worlds:
        changes = [int(_pick(t, a)['reached'])-int(_pick(t, b)['reached'])
                   for t in w['tasks'] if t['depth'] in depths]
        diff.append(sum(changes)/len(changes))
    return dict(**old.horizons.next_hidden._paired(np.array(diff)),
                wins=sum(d > 0 for d in diff), losses=sum(d < 0 for d in diff), ties=diff.count(0))


def _stats(tasks, name):
    arm = [_pick(t, name) for t in tasks]
    base = [_pick(t, 'log') for t in tasks]
    pairs = list(zip(arm, base, strict=True))
    retry = name.startswith('retry_')
    return dict(goals=sum(s['reached'] for s in arm), error=sum(s['error'] for s in arm),
                original=sum(s['original'] for s in arm),
                perfect=sum(s['model_error'] == 0 for s in arm),
                gains=sum(s['reached'] and not l['reached'] for s, l in pairs),
                losses=sum(l['reached'] and not s['reached'] for s, l in pairs),
                saved_tasks=sum(s['saved'] > 0 for s in arm),
                saved_hits=sum(s['saved'] > 0 and s['reached'] for s in arm),
                repeated=sum(s['saved'] > 1 for s in arm),
                saved_then_lost=sum(s['saved'] > 0 and s['drop'] > 0 for s in arm),
                cut=sum(s['cut'] for s in arm),
                retries=sum(retry and s['expected_error'] > 0 for s in base),
                updates=sum((s['estimates']+s['transitions'])*(1+int(retry and s['expected_error'] > 0))
                            for s in base))


def _summary(worlds):
    names = (*ARMS, *('retry_'+k for k in ARMS[1:]))
    stats = {str(d): {k: _stats([w['tasks'][j] for w in worlds], k) for k in names}
             for j, d in enumerate(DEPTHS)}
    pairs = [('learned', k) for k in ARMS[:-1]] + [('retry_learned', 'log')]
    pairs += [('retry_learned', 'retry_'+k) for k in ARMS[1:-1]]
    held = [w for w in worlds if w['group'] in train122.HOLDOUT]
    diffs = {}
    for a, b in pairs:
        per = {str(d): _compare(worlds, a, b, [d]) for d in DEPTHS}
        diffs[a+'-'+b] = dict(long=_compare(worlds, a, b, DEPTHS[-2:]),
                              withheld=_compare(held, a, b, [32]), **per)
    budget = True
    for d in DEPTHS:
        cap = len(worlds)*sum(2*min(8, 2**t)*(d-t) for t in range(d))
        st = stats[str(d)]
        budget &= all(st[k]['updates'] == cap for k in ARMS)
        budget &= len({st['retry_'+k]['updates'] for k in ARMS[1:]}) == 1
    decision = dict(budget=budget,
                    maps=all(not w['wrong'] and not w['provisional'] for w in worlds),
                    forecasts=all(s[k]['perfect'] == len(worlds) for s in stats.values() for k in ARMS),
                    retained=all(s['retry_learned']['losses'] == 0 for s in stats.values()),
                    additional=diffs['retry_learned-log']['long']['supported'],
                    discarded=diffs['retry_learned-retry_kept']['long']['supported'],
                    fixed_control=diffs['retry_learned-retry_floor']['long']['supported'])
    decision['passed'] = all(decision.values())
    return stats, diffs, decision


def run(seed, pilot=False):
    graph = previous.design.frozen()
    model = load_model()
    worlds = [_trial(seed+i, g, graph, model)
              for i, g in enumerate(previous.GROUPS*(2 if pilot else 20))]
    stats, paired, decision = _summary(worlds)
    deps = (rank, train122, old, beam, old.fast120, old.horizons, old.horizons.next_hidden,
            previous, previous.flow, previous.alt, previous.certify118, previous.old,
            previous.old.previous, previous.old.prior, previous.old.prior.repair,
            previous.old.measure, previous.old.prior.parity, previous.old.prior.harmonic,
            previous.old.components, previous.old.select, previous.old.coloring)
    sources = {**previous.old.prior.repair._sources(),
               **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in deps},
               'flow120.c': old.fast120.DIGEST, 'model.json': sha256(MODEL.read_bytes()).hexdigest()}
    return dict(seed=seed, pilot=pilot, sources=sources, worlds=worlds,
                digest=shared_run.digest(worlds), stats=stats, paired=paired, decision=decision)


def verify(r):
    if r != run(r['seed'], r['pilot']):
        raise ValueError('Modular planning record did not reproduce')
