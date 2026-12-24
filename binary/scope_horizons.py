"""120. Paired planning at four horizons, with the same work per goal."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import fast120
import next_hidden
import scope_beam as beam
import scope_counter as previous
import shared_run
import weights120


GROUPS = previous.GROUPS
DEPTHS = beam.DEPTHS
ARMS = tuple(beam.ARMS)
MODEL = weights120.MODEL


def _execute(start, truth, field, word, depth):
    x = start
    for i in reversed(range(depth)):
        x = previous.world.step(x, field, truth[(word >> i) & 1])
    return x


def _task(planner, start, truth, field, word, depth):
    requested = word >> (32-depth)
    goal = _execute(start, truth, field, requested, depth)
    # Goals, not the words generating them, are provided to search.
    plans = planner.plan(goal, depth)
    outcomes = {}
    scores = {}
    for name, p in plans.items():
        if p.word not in outcomes:
            outcomes[p.word] = _execute(start, truth, field, p.word, depth)
        scores[name] = p.score(outcomes[p.word], goal, requested)
    return dict(depth=depth, requested=requested, start=sha256(start).hexdigest(),
                goal=sha256(goal).hexdigest(), scores=scores)


def _trial(seed, group, graph, model):
    src, truth, field = previous._setting(seed, group)
    c = previous._calibrate(seed, group, graph, src, truth, field)
    maps, costs, pending, inquiry, _ = previous._models(
        graph, c, lambda b, x: previous.world.step(x, field, truth[b]))
    routes = maps['safe']
    start = previous.patches._scenes(seed, 120101, 1)[0]
    planner = beam.Planner(graph, routes, start, model)
    word = int(np.random.default_rng([seed, 120102]).integers(1 << 32))
    tasks = [_task(planner, start, truth, field, word, d) for d in DEPTHS]
    correct = np.stack([previous.design.indices(law, field) for law in truth])
    wrong = routes != correct
    isolated = sum(int(a['site'] is not None)+int(a['source_site'] is not None) for a in c[3])
    return dict(seed=seed, group=group, routes=sha256(routes.astype('<i4').tobytes()).hexdigest(),
                wrong=int(wrong.sum()), false=int((wrong & ~pending['safe']).sum()),
                provisional=int(pending['safe'].sum()), questions=costs['safe'],
                measurements=shared_run.digest([c[3], inquiry]), boards=24+isolated+len(costs['safe']),
                grains=sum(a['grains'] for a in c[3])+sum(costs['safe']), tasks=tasks)


def _stats(worlds, j):
    result = {}
    for k in ARMS:
        arm = [w['tasks'][j]['scores'][k] for w in worlds]
        drop = [s['drop'] for s in arm]
        result[k] = dict(goals=sum(s['reached'] for s in arm),
                         original=sum(s['original'] for s in arm),
                         perfect=sum(s['model_error'] == 0 for s in arm),
                         error=sum(s['error'] for s in arm),
                         model_error=sum(s['model_error'] for s in arm),
                         drops=[drop.count(i) for i in range(1, DEPTHS[j]+1)],
                         surviving=[sum(d == 0 or d > t for d in drop)
                                    for t in range(1, DEPTHS[j]+1)],
                         **{a: arm[0][a] for a in ('leaves', 'transitions', 'estimates')})
    return result


def _compare(worlds, a, b, depths):
    """Average within each world before estimating the paired standard error."""
    delta = []
    for w in worlds:
        changes = [int(t['scores'][a]['reached'])-int(t['scores'][b]['reached'])
                   for t in w['tasks'] if t['depth'] in depths]
        delta.append(sum(changes)/len(changes))
    return dict(**next_hidden._paired(np.array(delta)), wins=sum(x > 0 for x in delta),
                losses=sum(x < 0 for x in delta), ties=delta.count(0))


def _summary(worlds):
    stats = {str(d): _stats(worlds, j) for j, d in enumerate(DEPTHS)}
    comparisons = [(k, 'cells') for k in ARMS if k != 'cells']
    comparisons.extend([('learned', 'equal'), ('both', 'early'), ('both', 'learned'),
                        ('log_early', 'log'), ('log_early', 'early')])
    diffs = {}
    for a, b in comparisons:
        per = {str(d): _compare(worlds, a, b, [d]) for d in DEPTHS}
        diffs[a+'-'+b] = dict(long=_compare(worlds, a, b, DEPTHS[-2:]), **per)

    def budget(task):
        d = task['depth']
        cap = sum(2*min(8, 2**t)*(d-t) for t in range(d))
        return all(s['estimates']+s['transitions'] == cap for s in task['scores'].values())

    decision = dict(budget=all(budget(t) for w in worlds for t in w['tasks']),
                    maps=all(not w['wrong'] and not w['provisional'] for w in worlds),
                    forecasts=all(s['perfect'] == len(worlds) for v in stats.values() for s in v.values()),
                    multiscale=diffs['learned-cells']['long']['supported'],
                    allocation=diffs['early-cells']['long']['supported'],
                    joint=diffs['both-cells']['long']['supported'])
    decision['passed'] = all(decision.values())
    return stats, diffs, decision


def run(seed, pilot=False):
    graph = previous.design.frozen()
    raw = MODEL.read_bytes()
    model = json.loads(raw)
    if model['training'] != weights120.SOURCE:
        raise ValueError('Unexpected training record')
    worlds = [_trial(seed+i, g, graph, model)
              for i, g in enumerate(GROUPS*(2 if pilot else 12))]
    stats, diffs, decision = _summary(worlds)
    deps = (beam, fast120, weights120, weights120.previous, previous, previous.flow,
            previous.alt, previous.certify118, previous.old, previous.old.previous,
            previous.old.prior, previous.old.prior.repair, previous.old.measure,
            previous.old.prior.parity, previous.old.prior.harmonic, previous.old.components,
            previous.old.select, previous.old.coloring)
    sources = {**previous.old.prior.repair._sources(),
               **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in deps},
               'flow120.c': fast120.DIGEST, 'weights.json': sha256(raw).hexdigest()}
    return dict(seed=seed, pilot=pilot, sources=sources, worlds=worlds,
                digest=shared_run.digest(worlds), stats=stats, paired=diffs, decision=decision)


def verify(r):
    if r != run(r['seed'], r['pilot']):
        raise ValueError('Horizon study did not reproduce')
