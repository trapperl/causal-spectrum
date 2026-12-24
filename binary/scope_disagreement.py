"""121. Replicate the log ranking and test whether the rejected prefixes help."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

import fast120
import scope_beam as beam
import scope_horizons as horizons
import shared_run


previous = horizons.previous
DEPTHS = beam.DEPTHS
ARMS = ('cells', 'log', 'one', 'two', 'near')
FLOOR = 1e-6
WIDTH = 8


def _select(name, log, cells):
    """Indices into the same word-sorted candidates. Preserve shared winners."""
    if name == 'cells':
        return cells[:WIDTH], [], []
    keep = log[:WIDTH]
    if name == 'log':
        return keep, [], []
    limit = {'one': 1, 'two': 2, 'near': 1}[name]
    other = cells[:WIDTH]
    remove = [j for j in reversed(keep) if j not in other][:limit]
    add = (log[WIDTH:WIDTH+len(remove)] if name == 'near' else
           [j for j in other if j not in keep][:limit])
    return [j for j in keep if j not in remove]+add, add, remove


@dataclass
class Traced(beam.Plan):
    ranks: list
    changes: list
    disputes: int

    def score(self, actual, goal, requested):
        out = super().score(actual, goal, requested)
        del out['kept']  # Recoverable from the permutations and policy.
        prefix = [requested >> t for t in reversed(range(len(self.kept)))]
        return dict(**out, ranks=self.ranks, disputes=self.disputes,
                    swaps=sum(len(a) for a, _ in self.changes),
                    saved=sum(p in a for p, (a, _) in zip(prefix, self.changes, strict=True)),
                    cut=sum(p in b for p, (_, b) in zip(prefix, self.changes, strict=True)))


class Planner(beam.Planner):
    def __init__(self, graph, routes, start):
        super().__init__(graph, routes, start, None)

    def plan(self, goal, depth, policies=ARMS):
        work = beam.cost(beam.widths(depth, False))
        active = {k: np.array([0], dtype=int) for k in policies}
        plans = {k: Traced(0, None, [], work, [], [], 0) for k in policies}
        parents, boards = np.array([0], dtype=np.int64), self.start[None]
        for t in range(depth):
            children = np.concatenate([previous.flow._advance(self.tables[b], boards,
                                                               self.routes[b], b) for b in (0, 1)])
            words = np.concatenate((2*parents, 2*parents+1))
            remaining = depth-t-1
            if remaining:
                guess = self.flow.project(children, remaining)
                wanted = goal == 1
                cells = ((guess-wanted)**2).sum((1, 2))
                prob = np.where(wanted, guess, 1.-guess)
                log = -np.log(np.clip(prob, FLOOR, 1.)).sum((1, 2))
            else:
                log = cells = (children != goal).sum((1, 2))
            for name, idx in active.items():
                # No arm sees a prefix it previously discarded. Sort before
                # ranking so that ties and the saved permutations are portable.
                cand = np.concatenate((idx, idx+len(parents)))
                cand = cand[np.argsort(words[cand])]
                ranks = [np.argsort(loss[cand], kind='stable').tolist() for loss in (log, cells)]
                chosen, add, remove = _select(name, *ranks)
                active[name] = cand[chosen]
                p = plans[name]
                p.kept.append(words[active[name]].tolist())
                p.ranks.append([''.join('0123456789abcdef'[j] for j in order) for order in ranks])
                p.changes.append((words[cand[add]].tolist(), words[cand[remove]].tolist()))
                p.disputes += int(set(ranks[0][:WIDTH]) != set(ranks[1][:WIDTH]))
            if remaining:
                union = np.unique(np.concatenate(list(active.values())))
                boards, parents = children[union], words[union]
                active = {k: np.searchsorted(union, idx) for k, idx in active.items()}
        children.setflags(write=False)
        for name, p in plans.items():
            p.word = p.kept[-1][0]
            p.prediction = children[active[name][0]]
        return plans


def _trial(seed, group, graph):
    src, truth, field = previous._setting(seed, group)
    c = previous._calibrate(seed, group, graph, src, truth, field)
    maps, costs, pending, inquiry, _ = previous._models(
        graph, c, lambda b, x: previous.world.step(x, field, truth[b]))
    routes = maps['safe']
    start = previous.patches._scenes(seed, 121101, 1)[0]
    planner = Planner(graph, routes, start)
    word = int(np.random.default_rng([seed, 121102]).integers(1 << 32))
    tasks = [horizons._task(planner, start, truth, field, word, d) for d in DEPTHS]
    correct = np.stack([previous.design.indices(law, field) for law in truth])
    wrong = routes != correct
    isolated = sum(int(a['site'] is not None)+int(a['source_site'] is not None) for a in c[3])
    return dict(seed=seed, group=group, routes=sha256(routes.astype('<i4').tobytes()).hexdigest(),
                wrong=int(wrong.sum()), false=int((wrong & ~pending['safe']).sum()),
                provisional=int(pending['safe'].sum()), questions=costs['safe'],
                measurements=shared_run.digest([c[3], inquiry]), boards=24+isolated+len(costs['safe']),
                grains=sum(a['grains'] for a in c[3])+sum(costs['safe']), tasks=tasks)


def _stats(tasks, name):
    arm = [t['scores'][name] for t in tasks]
    log = [t['scores']['log']['reached'] for t in tasks]
    paired = list(zip(arm, log, strict=True))
    return dict(goals=sum(s['reached'] for s in arm),
                original=sum(s['original'] for s in arm),
                perfect=sum(s['model_error'] == 0 for s in arm),
                error=sum(s['error'] for s in arm),
                drops=[sum(s['drop'] == i for s in arm) for i in range(1, tasks[0]['depth']+1)],
                saved_tasks=sum(s['saved'] > 0 for s in arm),
                saved_hits=sum(s['saved'] > 0 and s['reached'] for s in arm),
                saved_wins=sum(s['saved'] > 0 and s['reached'] and not l for s, l in paired),
                cut_losses=sum(s['cut'] > 0 and not s['reached'] and l for s, l in paired),
                wins=sum(s['reached'] and not l for s, l in paired),
                losses=sum(l and not s['reached'] for s, l in paired),
                **{a: sum(s[a] for s in arm) for a in ('disputes', 'swaps', 'saved', 'cut')},
                **{a: arm[0][a] for a in ('leaves', 'transitions', 'estimates')})


def _summary(worlds):
    stats = {str(d): {k: _stats([w['tasks'][j] for w in worlds], k) for k in ARMS}
             for j, d in enumerate(DEPTHS)}
    pairs = [('log', 'cells'), ('one', 'log'), ('two', 'log'), ('near', 'log'),
             ('one', 'near'), ('two', 'one')]
    diffs = {}
    for a, b in pairs:
        per = {str(d): horizons._compare(worlds, a, b, [d]) for d in DEPTHS}
        diffs[a+'-'+b] = dict(long=horizons._compare(worlds, a, b, DEPTHS[-2:]), **per)

    def budget(task):
        d = task['depth']
        cap = sum(2*min(8, 2**t)*(d-t) for t in range(d))
        return all(s['estimates']+s['transitions'] == cap and s['leaves'] == 16
                   for s in task['scores'].values())

    decision = dict(budget=all(budget(t) for w in worlds for t in w['tasks']),
                    maps=all(not w['wrong'] and not w['provisional'] for w in worlds),
                    forecasts=all(s['perfect'] == len(worlds) for v in stats.values() for s in v.values()),
                    replication=diffs['log-cells']['long']['supported'])
    decision['passed'] = all(decision.values())
    return stats, diffs, decision


def run(seed, pilot=False):
    graph = previous.design.frozen()
    worlds = [_trial(seed+i, g, graph) for i, g in enumerate(previous.GROUPS*(2 if pilot else 20))]
    stats, paired, decision = _summary(worlds)
    deps = (beam, fast120, horizons, horizons.next_hidden, previous, previous.flow,
            previous.alt, previous.certify118, previous.old, previous.old.previous,
            previous.old.prior, previous.old.prior.repair, previous.old.measure,
            previous.old.prior.parity, previous.old.prior.harmonic, previous.old.components,
            previous.old.select, previous.old.coloring)
    sources = {**previous.old.prior.repair._sources(),
               **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in deps},
               'flow120.c': fast120.DIGEST}
    return dict(seed=seed, pilot=pilot, sources=sources, worlds=worlds, floor=FLOOR,
                digest=shared_run.digest(worlds), stats=stats, paired=paired, decision=decision)


def verify(r):
    if r != run(r['seed'], r['pilot']):
        raise ValueError('Disagreement study did not reproduce')
