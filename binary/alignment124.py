"""Post-score diagnostic only. Resolve two compatible alignments with two boards."""
from hashlib import sha256
from itertools import permutations
import json

import numpy as np

import scope_guard as study
import shared_run


prev = study.previous
solver = prev.alt.solver
SOURCE = '97747bc446242dfe610fb883ec9b1d752768385484bc15d23ec82c282396a7dc'


def proposals(masks, offsets):
    """Choose unresolved sites and one witness to distinguish two alignments.

    An alignment maps labels in command 0 to labels in command 1.
    Use necessary masks only. No command truth or future board enters.
    """
    a, b = masks
    orders = [p for p in permutations(range(3)) if (a & b[list(p)]).any(0).all()]
    if len(orders) != 2:
        raise ValueError('Expected two possible alignments')
    free = (a.sum(0) > 1) & (b.sum(0) > 1)
    candidates = [a & b[list(p)] for p in orders]
    witness = np.flatnonzero(~free & ~(candidates[0] & candidates[1]).any(0))
    if not len(witness):
        raise ValueError('No single separating witness')
    anchor = int(witness[0])
    sites = np.append(np.flatnonzero(free), anchor)
    support = a[:, sites]
    if not (support == support[:, [0]]).all() or support[:, 0].sum() != 2:
        raise ValueError('Need a common pair of candidate displacements')
    pair = np.flatnonzero(support[:, 0])
    dest = solver.addresses(offsets[0])[pair].T
    split = prev.old.coloring._split(dest, sites)
    if split is None:
        raise ValueError('No separating stripes')
    halves, proof = split
    boards = []
    for origins in halves:
        x = prev.old.coloring._board(origins)
        possible = dest[origins]
        if (np.unique(possible).size != possible.size or x.ravel()[possible].all(1).any()):
            raise ValueError('Landing sets are not separated and observable')
        boards.append(x)
    return orders, anchor, pair, boards, proof


def certificate(graph, views, offsets, pins, masks, orders):
    """Check the conditions for the counting and probe lower bounds in alignment.md."""
    a, b = masks
    free = (a.sum(0) > 1) & (b.sum(0) > 1)
    if not free.any():
        raise ValueError('Expected independent sites')
    sites = np.flatnonzero(free)
    both = []
    triples = []
    for v, shifts, pin, mask in zip(views, offsets, pins, masks, strict=True):
        if len(set(shifts)) != 3 or (pin and free[pin[0]]):
            raise ValueError('Invalid offsets or pin')
        pair = np.flatnonzero(mask[:, sites[0]])
        if len(pair) != 2 or not mask[pair][:, sites].all() or mask[:, sites].sum() != 2*len(sites):
            raise ValueError('Expected a common binary choice on every free site')
        both.append(pair)
        dest = solver.addresses(shifts)[pair][:, sites]
        panels = v.x.reshape(4, -1)
        if not (panels[:, sites].sum(0) == 1).all():
            raise ValueError('Invalid calibration coverage')
        panel = panels[:, sites].argmax(0)
        if not (panels[panel, dest] == 1).all():
            raise ValueError('Free choice can affect a calibration arrival')
        triples.append(int(free[dest].all(0).sum()))
    if min(triples) == 0:
        raise ValueError('One-board lower bound unavailable')
    for order in orders:
        mask = a & b[list(order)]
        if (not np.array_equal(mask.sum(0), 1+free)
                or set(np.array(order)[both[0]]) != set(both[1])):
            raise ValueError('Unproved binary factorization')
        # One completion per alignment suffices because every free choice is blocked.
        label = mask.argmax(0)
        for i, ids in enumerate((label, np.asarray(order)[label])):
            route = solver.addresses(offsets[i])[ids, np.arange(len(label))]
            v = views[i]
            if not np.array_equal(prev.design.predict(graph, v.x, route, i), v.y):
                raise ValueError('Inconsistent calibration')
            if pins[i]:
                j, direction = pins[i]
                if offsets[i][ids[j]] != direction:
                    raise ValueError('Inconsistent pin')
    return dict(free=len(sites), internal_triples=triples, log2_maps=len(sites)+1,
                min_boards=2, min_grains=len(sites)+1)


def recover(graph, views, offsets, pins, observe):
    masks, count = solver.solve(views, offsets, pins)
    if count != 2:
        raise ValueError('Requires two surviving alignments')
    orders, anchor, pair, boards, proof = proposals(masks, offsets)
    checked = certificate(graph, views, offsets, pins, masks, orders)
    answers = [observe(0, x) for x in boards]
    a, b = [m.copy() for m in masks]
    address = solver.addresses(offsets[0])
    for x, y in zip(boards, answers, strict=True):
        sites = np.flatnonzero(x)
        landing = address[pair][:, sites]
        moved = (x.ravel()[landing] == 0) & (y.ravel()[landing] == 1)
        blocked = x.ravel()[landing] == 1
        choice = np.where(moved.any(0), moved, blocked)
        if not (choice.sum(0) == 1).all():
            raise ValueError('No unique direction for a measured site')
        a[:, sites] = False
        a[pair[choice.argmax(0)], sites] = True
    possible = [(p, a & b[list(p)]) for p in orders if (a & b[list(p)]).any(0).all()]
    if len(possible) != 1 or not (possible[0][1].sum(0) == 1).all():
        raise ValueError('Unresolved map')
    order, supported = possible[0]
    label = supported.argmax(0)
    routes = np.stack([solver.addresses(k)[ids, np.arange(len(label))]
                       for k, ids in zip(offsets, (label, np.asarray(order)[label]), strict=True)])
    history = [(i, v.x, v.y) for i, v in enumerate(views)]
    history.extend((0, x, y) for x, y in zip(boards, answers, strict=True))
    if any(not np.array_equal(prev.design.predict(graph, x, routes[i], i), y) for i, x, y in history):
        raise ValueError('Additional evidence contradicts the inferred map')
    return routes, dict(certificate=checked, orders=orders, anchor=anchor, shifts=[offsets[0][j] for j in pair],
                        stripe=proof, grains=[int(x.sum()) for x in boards],
                        responses=[sha256(y).hexdigest() for y in answers], alignment=order,
                        unresolved=[int((m.sum(0) > 1).sum()) for m in masks])


def run():
    r = json.loads((study.MODEL.parent/'summary.json').read_bytes())['result']
    if shared_run.digest(r) != SOURCE:
        raise ValueError('Expected the frozen 124 score')
    w, = [w for w in r['worlds'] if w['wrong'] or w['provisional']]
    graph = prev.design.frozen()
    seed = w['seed']
    src, truth, field = prev._setting(seed, w['group'])
    def observe(bit, x):
        return prev.world.step(x, field, truth[bit])
    c = prev._calibrate(seed, w['group'], graph, src, truth, field)
    maps, _, _, inquiry, status = prev._models(graph, c, observe)
    if (shared_run.digest([c[3], inquiry]) != w['measurements']
            or sha256(maps['safe'].astype('<i4').tobytes()).hexdigest() != w['routes']):
        raise ValueError('Original observations changed')
    _, reason = prev.old.measure.deduce(*c[:3], c[5])
    replay = [int((prev.design.predict(graph, v.x, maps['safe'][b], b) != v.y).sum())
              for b, v in enumerate(c[0])]
    routes, detail = recover(graph, *c[:3], observe)
    correct = np.stack([prev.design.indices(t, field) for t in truth])
    def errors(m):
        return (m != correct).sum(1).tolist()
    board = prev.patches._scenes(seed, 114006, 1)[0]
    cmds = np.random.default_rng([seed, 114007]).integers(2, size=prev.world.STEPS, dtype='u1')
    paths = [prev.old.stencil.forecast(graph, m, board, cmds) for m in (maps['safe'], routes)]
    path_errors = prev.world.score(field, truth, board, cmds, paths)['errors']
    start = prev.patches._scenes(seed, 124101, 1)[0]
    word = int(np.random.default_rng([seed, 124102]).integers(1 << 32))
    planner = study.Planner(graph, routes, start, study.load_model())
    plans = []
    for t in w['tasks']:
        task = study._task(planner, start, truth, field, word, t['depth'])
        if t['goal'] != task['goal'] or t['start'] != task['start']:
            raise ValueError('Different planning task')
        plans.append(dict(depth=t['depth'], error={k: study._picked(task, k)['error'] for k in study.ARMS},
                          paid=len(task['scores']), bad=sum(s['model_error'] > 0 for s in task['scores'].values())))
    # Check the gate on the independent retention task using the original guessed map.
    check = prev.patches._scenes(seed, 124201, 1)[0]
    target = int(np.random.default_rng([seed, 124202]).integers(256))
    goal = study.old.horizons._execute(check, truth, field, target, 8)
    original = study.Planner(graph, maps['safe'], check, study.load_model())
    results = original.plan(goal, 8, ['log', 'two'])
    selected, passes = original.protected(goal, 8)
    regression = dict(passes=passes, selected=selected.word,
                      predicted={k: int((p.prediction != goal).sum()) for k, p in results.items()},
                      realized={k: int((study.old.horizons._execute(check, truth, field, p.word, 8) != goal).sum())
                                for k, p in results.items()})
    return dict(source=SOURCE, exploratory=True, retention_goal=regression, seed=seed, prior=status, reason=reason,
                original_replay_errors=replay, wrong_before=errors(maps['safe']), wrong_after=errors(routes),
                path_errors=path_errors, plans=plans, **detail)


if __name__ == '__main__':
    print(shared_run.encode(run()).decode())
