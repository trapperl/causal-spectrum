"""Post-score diagnosis of 118's unsupported world. No changes to the score."""
from collections import Counter
from itertools import permutations
import json
from pathlib import Path

import numpy as np

import scope_consistency as solver
import scope_pair as run
import scope_questions as questions


def _check(ok):
    if not ok:
        raise ValueError('Expected an identifiable single omission')


def witnesses(source):
    """Only accept singleton offsets at the very same source origin."""
    masks = [questions.candidates(x, y) for x, y in source]
    common = (masks[0].sum(0) == 1) & (masks[1].sum(0) == 1)
    indices = [m[:, common].argmax(0) for m in masks]
    return Counter((questions.WINDOW[i], questions.WINDOW[j])
                   for i, j in zip(*indices, strict=True))


def plan(graph, source, views, offsets, pins):
    """Use the fully observed command to locate the missing class on the target.

    Both layouts share the same direction correspondence. Only the measured
    transitions, known directions and pin responses enter this calculation.
    """
    _check(sorted(map(len, offsets)) == [2, 3])
    missing = next(b for b, dirs in enumerate(offsets) if len(dirs) == 2)
    full = 1-missing
    _check(pins[missing] is None)
    pairs = witnesses(source)
    aligned = {p[full]: p[missing] for p in pairs}
    _check(len(pairs) == len(aligned) == 2 and set(aligned) <= set(offsets[full])
           and set(aligned.values()) == set(offsets[missing]))
    support, count = solver.solve([views[full]], [offsets[full]], [pins[full]])
    _check(count == 1 and (support[0].sum(0) == 1).all())
    labels = support[0].argmax(0).reshape(run.N, run.N)
    routes = run.design.indices(offsets[full], labels)
    panel = views[full]
    _check(np.array_equal(run.design.predict(graph, panel.x, routes, full), panel.y))
    unknown = next(i for i, d in enumerate(offsets[full]) if d not in aligned)
    sites = np.flatnonzero(labels == unknown)
    _check(len(sites) > 0)
    panel = views[missing]
    possible = {}
    for delta in questions.WINDOW:
        if delta in offsets[missing]:
            continue
        ordered = tuple(aligned.get(d, delta) for d in offsets[full])
        candidate = run.design.indices(ordered, labels)
        if np.array_equal(run.design.predict(graph, panel.x, candidate, missing), panel.y):
            possible[delta] = candidate
    _check(bool(possible))
    choices = {}
    for delta, candidate in possible.items():
        entry = [routes, routes]
        entry[missing] = candidate
        choices[delta] = np.stack(entry)
    info = dict(command=missing, origins=len(sites), site=int(sites[0]),
                witnesses=[[list(a), list(b), n] for (a, b), n in sorted(pairs.items())],
                tested=len(questions.WINDOW)-len(offsets[missing]),
                compatible=[list(d) for d in choices])
    return choices, info


def resolve(choices, info, observe):
    if len(choices) == 1:
        return next(iter(choices.values())), None
    answer = questions.ask(info['site'], lambda x: observe(info['command'], x))
    _check(answer in choices)
    return choices[answer], answer


def without_transfer(graph, views, offsets, pins, b):
    """Keep the known direction sets but allow any pairing on the target."""
    full = 1-b
    support, count = solver.solve([views[full]], [offsets[full]], [pins[full]])
    _check(count == 1 and (support[0].sum(0) == 1).all())
    labels = support[0].argmax(0).reshape(run.N, run.N)
    panel = views[b]
    tested, possible = 0, []
    for delta in questions.WINDOW:
        if delta in offsets[b]:
            continue
        for ordered in permutations((*offsets[b], delta)):
            tested += 1
            candidate = run.design.indices(ordered, labels)
            if np.array_equal(run.design.predict(graph, panel.x, candidate, b), panel.y):
                possible.append(candidate)
    # A lone grain gives exactly one destination. Within a class the
    # number of distinct answers is translation invariant.
    origins = [int(np.flatnonzero(labels == j)[0]) for j in np.unique(labels)]
    widths = [len({int(r[i]) for r in possible}) for i in origins]
    _check(max(widths) < len(possible))
    i = origins[int(np.argmax(widths))]
    for j in range(labels.size):
        if labels.flat[j] == labels.flat[i]:
            continue
        x = run.coloring._board([i, j])
        outcomes = {run.design.predict(graph, x, r, b).tobytes(): r for r in possible}
        if len(outcomes) == len(possible):
            return x, outcomes, dict(tested=tested, compatible=len(possible),
                                     max_single_answers=max(widths), sites=[i, j])
    raise ValueError('No separating pair found')


def diagnose(record):
    r = record['result']
    _check(record['sha256'] == run.shared_run.digest(r) and not r['pilot'])
    failure, = [(r['seed']+i, w) for i, w in enumerate(r['worlds']) if w['status'] != 'ready']
    seed, w = failure
    _check(w['reason'] == 'incomplete' and w['group'] == 'double')
    graph = run.design.frozen()
    truth, target = run._setting(seed, w['group'])
    views, offsets, pins, actions, _ = run.prior._calibrate(seed, w['group'], graph, truth, target)
    src = run.inquiry.source_field(seed, 1)
    source = []
    for b, a in enumerate(actions):
        x = run.patches._scenes(seed, 114002+b, 8)
        x[:, src == 2] = 0
        y = run.world.step(x, src, truth[b])
        _check(run.grid._hash(x, y) == a['source'] and a['source_site'] is None)
        _check(a == {k: v for k, v in w['actions'][b].items() if k != 'truth'})
        source.append((x, y))

    choices, info = plan(graph, source, views, offsets, pins)
    b = info['command']
    control, outcomes, comparison = without_transfer(graph, views, offsets, pins, b)
    routes, answer = resolve(choices, info, lambda b, x: run.world.step(x, target, truth[b]))
    other = outcomes[run.world.step(control, target, truth[b]).tobytes()]
    start = run.patches._scenes(seed, 114006, 1)[0]
    cmds = np.random.default_rng([seed, 114007]).integers(2, size=run.world.STEPS, dtype='u1')
    paths = run.stencil.forecast(graph, routes, start, cmds)
    goal_start = run.patches._scenes(seed, 118101, 1)[0]
    table = run.challenge.predict(graph, routes, goal_start)

    # Evaluation only. Exhibit a source layout consistent with each history.
    matched = 0
    for delta in choices:
        alt = tuple(d if d in offsets[b] else delta for d in truth[b])
        _check(np.array_equal(run.world.step(source[b][0], src, alt), source[b][1]))
        _check(np.array_equal(run.world.step(views[b].x, target, alt), views[b].y))
        matched += 1
    expected = np.stack([run.design.indices(d, target) for d in truth])
    comparison['wrong_links'] = int((other != expected[b]).sum())
    score = run.world.score(target, truth, start, cmds, [paths])
    actual = run.challenge._table(goal_start, lambda x, k: run.world.step(x, target, truth[k]))
    _check(score['truth'] == w['truth'] and run.grid._hash(actual) == w['challenge']['truth'])
    requested = np.asarray(w['challenge']['requested'])
    chosen = run.challenge.choose(table, actual[requested])
    goals = run.challenge._score(table, actual, requested, chosen)
    return dict(seed=seed, post_score=True, **info, histories_replayed=matched,
                without_transfer=comparison,
                extra_transitions=int(answer is not None), answer=answer,
                wrong_links=int((routes != expected).sum()), path_errors=score['errors'][0],
                endpoints=goals['exact_endpoints'], reached=goals['exact_goals'],
                chosen=chosen.tolist())


if __name__ == '__main__':
    folder = Path(__file__).resolve().parents[1]/'results/118-pair'
    print(json.dumps(diagnose(json.loads((folder/'summary.json').read_bytes())), sort_keys=True))
