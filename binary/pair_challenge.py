"""118 downstream control. Predict all eight-command endpoints, then see goals."""
import numpy as np

import extend_inputs as grid
import scope_design as design
import scope_patches as patches
import stencil_world as world


DEPTH = 8
WORDS = 1 << DEPTH
GOALS = 4
METHODS = ('joint', 'prior')


def _table(start, advance):
    """Reuse prefixes. Row i follows the eight bits of i, most significant first."""
    level = start[None]
    for _ in range(DEPTH):
        children = np.empty((2*len(level), *start.shape), dtype='u1')
        for bit in (0, 1):
            children[bit::2] = advance(level, bit)
        level = children
    level.setflags(write=False)
    return level


def predict(graph, routes, start):
    return _table(start, lambda x, bit: design.predict(graph, x, routes[bit], bit))


def choose(table, goals):
    """Deterministic exact search under the learned model. Break ties by index."""
    return np.array([(table != goal).sum((1, 2)).argmin() for goal in goals])


def _score(table, actual, requested, chosen):
    if table.flags.writeable or table.shape != actual.shape:
        raise ValueError('Expected immutable endpoint table')
    errors = (table != actual).sum((1, 2))
    return dict(prediction=grid._hash(table), chosen=chosen.tolist(),
                exact_goals=int((actual[chosen] == actual[requested]).all((1, 2)).sum()),
                exact_programs=int((chosen == requested).sum()),
                exact_endpoints=int((errors == 0).sum()), worst_error=int(errors.max()))


def run(seed, graph, routes, target, truth):
    """Only the evaluator sees the hidden commands, layout and realized endpoints."""
    start = patches._scenes(seed, 118101, 1)[0]
    tables = {'joint': predict(graph, routes['joint'], start)}
    # Same graph, start and inferred routes imply identical predictions.
    tables['prior'] = (tables['joint'] if np.array_equal(routes['joint'], routes['prior'])
                       else predict(graph, routes['prior'], start))
    actual = _table(start, lambda x, bit: world.step(x, target, truth[bit]))
    requested = np.random.default_rng([seed, 118102]).integers(WORDS, size=GOALS)
    goals = actual[requested]
    choices = {k: choose(tables[k], goals) for k in METHODS}
    # Every command word reproducing a goal earns credit, even on collisions.
    matches = [int((actual == goal).all((1, 2)).sum()) for goal in goals]
    return dict(start=grid._hash(start), truth=grid._hash(actual),
                requested=requested.tolist(), matches=matches,
                scores={k: _score(tables[k], actual, requested, choices[k]) for k in METHODS})


def summarize(records):
    n = len(records)
    scores = {}
    for name in METHODS:
        items = [r['scores'][name] for r in records]
        scores[name] = dict(exact_goals=sum(m['exact_goals'] for m in items),
                            exact_programs=sum(m['exact_programs'] for m in items),
                            exact_endpoints=sum(m['exact_endpoints'] for m in items),
                            exact_tables=sum(m['exact_endpoints'] == WORDS for m in items),
                            worst_error=max(m['worst_error'] for m in items))
    matches = [k for r in records for k in r['matches']]
    return dict(worlds=n, goals=GOALS*n, endpoints=WORDS*n, scores=scores,
                random_rate=sum(matches)/(GOALS*n*WORDS),
                ambiguous_goals=sum(k > 1 for k in matches))
