"""Retest 125's deployed choices, then probe its blind cases and paired twins.

Historical diagnostics only. Compare all locked words and trajectories against
a flat sender-count reference. Keep changed-law twins outside historical totals.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import bridge127
import replay125 as ref
import schedule127
import scope_witness as prior
import shared_run
import theorem127


old = prior.old


def check(ok, what):
    if not ok:
        raise ValueError('Historical 125 discrepancy in '+what)


def source():
    p = Path(__file__).resolve().parents[1]/'results/125-witness/summary.json'
    record = json.loads(p.read_bytes())
    r = record['result']
    check(record['sha256'] == shared_run.digest(r) == ref.SOURCE, 'source')
    check([(w['seed'], w['group']) for w in r['worlds']] ==
          list(enumerate(prior.layouts.GROUPS*12, 22500000)), 'world list')
    return r['worlds']


def _truth(law, field):
    return np.stack([ref.flat._addresses(d)[field.ravel(), ref.flat.SITES] for d in law])


def _score(seed, graph, model, law, field, routes):
    truth = _truth(law, field)
    board = old.patches._scenes(seed, 125002, 1)[0]
    cmds = np.random.default_rng([seed, 125003]).integers(2, size=32, dtype='u1')
    forecast = old.old.stencil.forecast(graph, routes, board, cmds)
    check(np.array_equal(forecast, ref.paths(board, cmds, routes)), 'path prediction')
    actual = ref.paths(board, cmds, truth)
    errors = (forecast != actual).sum((0, 2, 3)).tolist()
    start = old.patches._scenes(seed, 125004, 1)[0]
    word = int(np.random.default_rng([seed, 125005]).integers(1 << 16))
    goal = ref.reference._endpoint(start, truth, 16, word).reshape(start.shape)
    plans = prior._plan(graph, model, routes, start, goal, law, field)
    for p in plans.values():
        result = ref.reference._endpoint(start, truth, 16, p['word'])
        predicted = ref.reference._endpoint(start, routes, 16, p['word'])
        check((result != goal.ravel()).sum() == p['error'] and
              (result != predicted).sum() == p['prediction'], 'plan endpoint')
    task = dict(truth=ref.digest(truth.astype('<i4')), start=ref.digest(start),
                goal=ref.digest(goal), requested=word, path_truth=ref.digest(actual))
    score = dict(wrong=int((routes != truth).sum()), routes=ref.digest(routes.astype('<i4')),
                 errors=errors, paths=errors.count(0), plans=plans)
    return task, score


def _old(w, graph, model, law, field, c):
    def no_extra(*args):
        raise ValueError('Unexpected baseline observation')
    maps, costs, pending, inquiry, status = old._models(graph, c, no_extra)
    check(not costs['safe'] and status == w['frozen_status'] and
          shared_run.digest([c[3], inquiry]) == w['seen'], 'calibration')
    proposal = prior.learner.prepare(graph, *c[:3])
    check(proposal.info == w['proposal'], '125 proposal')
    routes = maps['safe']
    opened = np.broadcast_to(pending['safe'], routes.shape)
    info = {}
    if proposal.panels:
        panels = proposal.panels
        answers = [old.world.step(x, field, law[b]) for b, x in panels]
        routes, opened, info = prior.learner.decode(proposal, panels, answers, routes, link_mask=True)
        info['evidence'] = ref.digest(*[x for _, x in panels], *answers)
    task, score = _score(w['seed'], graph, model, law, field, routes)
    score.update(extra=[int(x.sum()) for _, x in proposal.panels], decode=info,
                 pending=int(opened.sum()), false=int((~opened & (routes != _truth(law, field))).sum()))
    check(all(w[k] == v for k, v in task.items()) and score == w['scores']['designed'],
          '125 decisions')
    return routes


def _schedule(q, panels):
    # One free origin shared between commands. All others occur exactly once.
    hits = np.zeros((2, 2304), int)
    for b, x in panels:
        check(b in (0, 1) and x.shape == (48, 48) and np.isin(x, [0, 1]).all(), 'panel')
        shifts = tuple(dx for _, dx in q.info['shifts'][b])
        check(all(theorem127.criterion(48, shifts, np.flatnonzero(row).tolist())
                  for row in x), 'panel ambiguity')
        hits[b] += x.ravel()
    common = np.flatnonzero(hits.all(0))
    check(len(panels) in (2, 3) and len(common) == 1 and hits.max() == 1
          and np.array_equal(np.flatnonzero(hits.any(0)), q.sites), 'anchor budget')
    return int(common[0])


def _recover(seed, graph, model, field, law, q, panels, baseline):
    answers = [old.world.step(x, field, law[b]) for b, x in panels]
    routes, pending, details = bridge127.decode(q, panels, answers, baseline)
    task, score = _score(seed, graph, model, law, field, routes)
    check(not pending.any() and not details['remaining'] and score['wrong'] == 0
          and score['paths'] == 2 and all(not p['prediction'] for p in score['plans'].values()),
          'recovered map')
    return dict(replies=ref.digest(*answers), goal=task['goal'], paths=score['paths'],
                orders=details['orders'], routes=score['routes'], plans=score['plans'])


def _world(args):
    w, graph, model = args
    seed, group = w['seed'], w['group']
    src, law, field = prior.layouts.setting(seed, group)
    c = prior.layouts.calibrate(seed, group, graph, src, law, field)
    q = bridge127.inspect(graph, *c[:3])
    check((q is not None) == (group == 'blind'), '127 eligibility')
    baseline = _old(w, graph, model, law, field, c)
    if q is None:
        return None
    panels, _ = schedule127.design(q)
    anchor = _schedule(q, panels)
    # Swap only the two hidden horizontal directions of target command 1.
    # Recheck the actual history, then reuse the exact same scheduled panels.
    a, b, d = law[1]
    twin = law[0], (b, a, d)
    other = prior.layouts.calibrate(seed, group, graph, src, twin, field)
    check(c[1:4] == other[1:4] and all(np.array_equal(v.x, u.x) and np.array_equal(v.y, u.y)
          for v, u in zip(c[0], other[0], strict=True)), 'twin evidence')
    original, reversed_pair = [_recover(seed, graph, model, field, t, q, panels, baseline)
                               for t in (law, twin)]
    check(original['routes'] == w['truth'] and original['goal'] == w['goal']
          and original['orders'] != reversed_pair['orders']
          and original['replies'] != reversed_pair['replies'], 'twin separation')
    return dict(seed=seed, free=len(q.sites), anchor=anchor, sizes=[int(x.sum()) for _, x in panels],
                commands=[int(b) for b, _ in panels], panels=ref.digest(*[x for _, x in panels]),
                original=original, twin=reversed_pair)


def _counts(rows):
    return dict(worlds=len(rows), paths=sum(r['paths'] for r in rows),
                goals={k: sum(r['plans'][k]['error'] == 0 for r in rows) for k in prior.POLICIES})


def run():
    worlds = source()
    prior.guard.old.fast120._backend()
    graph, model = old.design.frozen(), prior.guard.load_model()
    with ProcessPoolExecutor(max_workers=3) as pool:
        checks = list(pool.map(_world, [(w, graph, model) for w in worlds]))
    blind = [r for r in checks if r is not None]
    before = [w['scores']['designed'] for w in worlds]
    after = [r['original'] if r else prior_row for r, prior_row in zip(checks, before, strict=True)]
    costs = [r['sizes'] for r in blind]
    retained = [s for s, r in zip(before, checks, strict=True) if r is None]
    return dict(source=ref.SOURCE, historical=True, before=_counts(before), after=_counts(after),
                unchanged=_counts(retained), twins=_counts([r['twin'] for r in blind]),
                maps_before=sum(s['wrong'] == 0 for s in before),
                maps_after=len(blind)+sum(s['wrong'] == 0 for s in retained),
                gains={k: sum(a['plans'][k]['error'] == 0 and b['plans'][k]['error'] != 0
                              for a, b in zip(after, before, strict=True)) for k in prior.POLICIES},
                two_boards=sum(len(s) == 2 for s in costs), extra_boards=sum(map(len, costs)),
                extra_grains=sum(map(sum, costs)), blind=blind)


if __name__ == '__main__':
    print(shared_run.encode(run()).decode())
