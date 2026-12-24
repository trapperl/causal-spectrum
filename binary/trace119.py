"""Post-score 119 diagnostic. When did the beam discard the generating word?

Only the initial and requested boards enter search. The hidden word is used
afterward to label the retained prefix lists. A goal can have several solutions,
so reaching the goal and retaining the original sequence are separate events.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import scope_counter as study


ROOT = Path(__file__).resolve().parents[1]/'results/119-counter'
DEPTH, WIDTH = 24, 8


def _beam(graph, routes, start, goal):
    """Repeat the flow ranking with direct graph calls and record every rank."""
    flow = study.flow.Flow(routes, start)
    boards, words = start[None], [0]
    trace, ranks = sha256(), []
    transitions = estimates = 0
    for remaining in reversed(range(DEPTH)):
        children = np.concatenate([study.design.predict(graph, boards, routes[b], b)
                                   for b in (0, 1)])
        labels = [2*w+b for b in (0, 1) for w in words]
        transitions += len(labels)
        if remaining:
            expected = flow.project(children, remaining)
            score = ((expected-(goal == 1))**2).sum((1, 2))
            estimates += remaining*len(labels)
        else:
            score = (children != goal).sum((1, 2))
        order = sorted(range(len(labels)), key=lambda i: (score[i], labels[i]))
        ranks.append([labels[i] for i in order])
        words = ranks[-1][:WIDTH]
        boards = children[order[:WIDTH]]
        trace.update(np.array(words, dtype='<u8').tobytes())
    details = dict(chosen=words[0], digest=trace.hexdigest(),
                   prediction=study.old.grid._hash(boards[0]),
                   transitions=transitions, estimates=estimates, leaves=len(ranks[-1]))
    return boards[0], ranks, details


def _row(seed, w, graph):
    group, data = w['group'], w['long']
    source, truth, target = study._setting(seed, group)
    c = study._calibrate(seed, group, graph, source, truth, target)
    maps = study._models(graph, c, lambda b, x: study.world.step(x, target, truth[b]))[0]
    routes = maps['safe']
    if study.old.grid._hash(routes.astype('<i4')) != w['scores']['safe']['routes']:
        raise ValueError('Inferred map hash mismatch')
    start = study.patches._scenes(seed, 119101, 1)[0]
    requested = int(np.random.default_rng([seed, 119102]).integers(1 << DEPTH))
    goal = study._execute(start, truth, target, requested)
    if (data['depth'] != DEPTH or requested != data['requested'] or
            study.old.grid._hash(start) != data['start'] or study.old.grid._hash(goal) != data['goal']):
        raise ValueError('Goal task mismatch')

    forecast, ranks, details = _beam(graph, routes, start, goal)
    chosen = details['chosen']
    actual = study._execute(start, truth, target, chosen)
    details.update(original=chosen == requested, reached=np.array_equal(actual, goal),
                   error=int((actual != goal).sum()), expected_error=int((forecast != goal).sum()),
                   model_error=int((forecast != actual).sum()))
    if details != data['scores']['flow']:
        raise ValueError(f'Flow search trace or forecast mismatch at {seed}')

    positions = []
    for depth, candidates in enumerate(ranks, 1):
        prefix = requested >> (DEPTH-depth)
        rank = candidates.index(prefix)+1
        positions.append(rank)
        if rank > WIDTH:
            break
    first_drop = len(positions) if positions[-1] > WIDTH else None
    return dict(seed=seed, group=group, hit=details['reached'], original=details['original'],
                first_drop=first_drop, prefix_ranks=positions, digest=details['digest'])


def _counts(rows):
    depths = range(1, DEPTH+1)
    histogram = [sum(w['first_drop'] == d for w in rows) for d in depths]
    retained = [sum(w['first_drop'] is None or w['first_drop'] > d for w in rows) for d in depths]
    return dict(worlds=len(rows), first_drop=histogram, retained=retained,
                never_dropped=retained[-1], selected_original=sum(w['original'] for w in rows))


def run(record):
    r = record['result']
    if (record['study'] != 119 or study.shared_run.digest(r) != record['sha256'] or
            study.shared_run.digest(r['worlds']) != r['digest'] or study.DEPTH != DEPTH or
            study.SEARCH['flow'] != ('safe', WIDTH, 'flow')):
        raise ValueError('Expected intact experiment 119')
    graph = study.design.frozen()
    study.certify118.audit(graph)
    rows = [_row(r['seed']+i, w, graph) for i, w in enumerate(r['worlds'])]
    return dict(source=record['sha256'], pilot=r['pilot'], width=WIDTH, depths=list(range(1, DEPTH+1)),
                total=_counts(rows), hit=_counts([w for w in rows if w['hit']]),
                miss=_counts([w for w in rows if not w['hit']]), worlds=rows)


if __name__ == '__main__':
    print(json.dumps(run(json.loads((ROOT/'summary.json').read_bytes())),
                     sort_keys=True, separators=(',', ':'), allow_nan=False))
