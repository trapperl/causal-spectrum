"""123. Learn whether a cutoff change improves a completed plan."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import fork123 as gate
import scope_retain as base
import shared_run
import train123
import warning122


old, rank, previous, beam = base.old, base.rank, base.previous, base.beam
DEPTHS = base.DEPTHS
ARMS = ('log', 'floor', 'fixed', 'scheduled', 'learned', 'outcome')
MODEL = train123.ROOT/'123-outcomes'/'model.json'


def load_model():
    meta = json.loads(MODEL.read_bytes())
    weights = meta['weights']
    if (meta['sources'] != train123.SOURCES or meta['columns'] != list(gate.NAMES)
            or meta['depths'] != [24, 32] or meta['excluded'] != list(train123.HOLDOUT)
            or meta['ridge'] != gate.RIDGE or meta['scale'] != gate.SCALE
            or len(weights) != len(gate.NAMES)
            or not all(type(w) is int and -(2**31) <= w < 2**31 for w in weights)):
        raise ValueError('Unexpected gate or training split')
    cutoffs = {d: tuple(meta['cutoffs'][str(d)]) for d in DEPTHS}
    if (meta['best_step'] != 7 or any(len(v) != min(d, 20)-4 or v[-1] != 0
            or any(type(a) is not int or not 0 <= a <= 2**39 for a in v)
            or list(v) != sorted(v, reverse=True) for d, v in cutoffs.items())):
        raise ValueError('Invalid stopping rule')
    return dict(outcome=tuple(weights), cutoffs=cutoffs, learned=base.load_model()['learned'])


class Planner(base.Planner):
    def protected(self, goal, depth, retry='outcome'):
        return super().protected(goal, depth, retry)

    def plan(self, goal, depth, policies=ARMS):
        """Only identical board calculations are shared between the five comparisons."""
        if not policies or not set(policies) <= set(ARMS):
            raise ValueError('Unknown policy')
        switched = False
        work = beam.cost(beam.widths(depth, False))
        active = {k: np.array([0], dtype=int) for k in policies}
        hist = {k: np.zeros((1, len(rank.HISTORY))) for k in policies}
        plans = {k: base.Plan(0, None, [], work, [], [], [], {}) for k in policies}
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
                parent_ranks = order % len(idx)
                if name == 'log' and depth == 32 and t == 7:
                    # Read only. A high estimated benefit to switching warns of a miss.
                    scores = plans[name].confidence
                    scores['margin'] = float(log[cand[initial[7]]] - log[cand[initial[0]]])
                    if self.model is not None:
                        x = gate.features(t+1, left, values[cand], parent_ranks)
                        scores['outcome'] = -gate.value(self.model['outcome'], x)
                if name in ('fixed', 'scheduled', 'outcome') and gate.disputed(t+1, left):
                    if name == 'fixed' or (name == 'scheduled' and t+1 == 7):
                        chosen = gate.bonus(initial)
                    elif name == 'outcome' and not switched:
                        x = gate.features(t+1, left, values[cand], parent_ranks)
                        if gate.value(self.model['outcome'], x) > self.model['cutoffs'][depth][t-3]:
                            switched = True
                            chosen = gate.bonus(initial)
                elif left and name == 'floor':
                    chosen = np.argsort(values[cand, 2], kind='stable')
                elif left and name == 'learned':
                    x, new = rank.features(values[cand], hist[name][parent_ranks])
                    if len(raw) > 8:
                        loss = rank.loss(self.model[name], x, left)
                        chosen = np.argsort(loss, kind='stable')
                    hist[name] = new[chosen[:8]]
                active[name] = cand[chosen[:8]]
                p = plans[name]
                p.orders.append(base._encode(chosen))
                p.log_orders.append(base._encode(initial))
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
    selected = {k: k if base.select(plans['log'], plans[k], goal) else 'log' for k in ARMS[1:]}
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
    start = previous.patches._scenes(seed, 123101, 1)[0]
    planner = Planner(graph, routes, start, model)
    word = int(np.random.default_rng([seed, 123102]).integers(1 << 32))
    tasks = [_task(planner, start, truth, field, word, d) for d in DEPTHS]
    correct = np.stack([previous.design.indices(law, field) for law in truth])
    wrong = routes != correct
    isolated = sum(int(a['site'] is not None)+int(a['source_site'] is not None) for a in c[3])
    return dict(seed=seed, group=group, routes=sha256(routes.astype('<i4').tobytes()).hexdigest(),
                wrong=int(wrong.sum()), false=int((wrong & ~pending['safe']).sum()),
                provisional=int(pending['safe'].sum()), questions=costs['safe'],
                measurements=shared_run.digest([c[3], inquiry]), boards=24+isolated+len(costs['safe']),
                grains=sum(a['grains'] for a in c[3])+sum(costs['safe']), tasks=tasks)


def _warning(scores):
    """One step-eight forecast per world, with paired ROC comparisons."""
    hits = [s['confidence'] for s in scores if s['reached']]
    misses = [s['confidence'] for s in scores if not s['reached']]
    sizes = dict(successes=len(hits), failures=len(misses))
    if min(len(hits), len(misses)) < 5:
        return dict(**sizes, enough=False)
    matrices = {}
    for k in ('margin', 'outcome'):
        diff = np.subtract.outer([s[k] for s in hits], [s[k] for s in misses])
        matrices[k] = (diff > 0)+.5*(diff == 0)
    return dict(**sizes, enough=True, auc={k: float(m.mean()) for k, m in matrices.items()},
                paired=warning122._estimate(matrices['outcome']-matrices['margin']),
                chance=warning122._estimate(matrices['outcome']-.5))


def _summary(worlds):
    retries = ['retry_'+k for k in ARMS[1:]]
    stats = {str(d): {k: base._stats([w['tasks'][j] for w in worlds], k)
                      for k in (*ARMS, *retries)} for j, d in enumerate(DEPTHS)}
    held = [w for w in worlds if w['group'] in train123.HOLDOUT]
    pairs = [('outcome', b) for b in ARMS[:-1]]
    pairs += [('retry_outcome', b) for b in ('log', *retries[:-1])]
    paired = {}
    for a, b in pairs:
        per = {str(d): base._compare(worlds, a, b, [d]) for d in DEPTHS}
        paired[a+'-'+b] = dict(long=base._compare(worlds, a, b, DEPTHS[-2:]),
                               withheld=base._compare(held, a, b, DEPTHS[-2:]), **per)
    budget = True
    for d in DEPTHS:
        cap = sum(2*min(8, 2**t)*(d-t) for t in range(d))
        s = stats[str(d)]
        count = sum(w['tasks'][DEPTHS.index(d)]['scores']['log']['expected_error'] > 0 for w in worlds)
        budget &= all(s[k]['updates'] == cap*len(worlds) for k in ARMS)
        budget &= all(s[k]['updates'] == cap*(len(worlds)+count) for k in retries)
    decision = dict(budget=budget,
                    maps=all(not w['wrong'] and not w['provisional'] for w in worlds),
                    forecasts=all(s[k]['perfect'] == len(worlds) for s in stats.values() for k in ARMS),
                    retained=all(s['retry_outcome']['losses'] == 0 for s in stats.values()))
    for b in ('log', *retries[:-1]):
        decision['gain_over_'+b] = paired['retry_outcome-'+b]['long']['supported']
    decision['passed'] = all(decision.values())
    return stats, paired, decision


def _job(args):
    return _trial(*args)


def run(seed, pilot=False, *, replay=False):
    graph, model = previous.design.frozen(), load_model()
    old.fast120._backend()
    jobs = [(seed+i, g, graph, model) for i, g in enumerate(previous.GROUPS*(2 if pilot else 20))]
    # Keep scoring in one process so scope_run measures all threads' CPU time and memory.
    executor = ProcessPoolExecutor if replay else ThreadPoolExecutor
    with executor(max_workers=4) as pool:
        worlds = list(pool.map(_job, jobs))
    stats, paired, decision = _summary(worlds)
    scores = [w['tasks'][-1]['scores']['log'] for w in worlds]
    warning = dict(all=_warning(scores), alive=_warning([s for s in scores if not s['drop'] or s['drop'] > 8]))
    deps = (gate, train123, train123.retention122, warning122, base, rank, base.train122, old,
            beam, old.fast120, old.horizons, old.horizons.next_hidden, previous, previous.flow,
            previous.alt, previous.certify118, previous.old, previous.old.previous,
            previous.old.prior, previous.old.prior.repair, previous.old.measure,
            previous.old.prior.parity, previous.old.prior.harmonic,
            previous.old.components, previous.old.select, previous.old.coloring)
    sources = {**previous.old.prior.repair._sources(),
               **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in deps},
               'flow120.c': old.fast120.DIGEST, 'model122': sha256(base.MODEL.read_bytes()).hexdigest(),
               'model123': sha256(MODEL.read_bytes()).hexdigest()}
    return dict(seed=seed, pilot=pilot, sources=sources, worlds=worlds, digest=shared_run.digest(worlds),
                stats=stats, paired=paired, decision=decision, warning=warning)


def verify(r):
    if r != run(r['seed'], r['pilot'], replay=True):
        raise ValueError('Outcome planning record did not reproduce')
