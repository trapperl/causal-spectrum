"""112. Infer possible displacements on one layout, then design probes on another."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import scope_design as design
import scope_patches as patches
import shared_run
import stencil_world as world


N = patches.N
METHODS = ('discovered', 'shuffled', 'ordinary', 'supplied', 'known')
RANGE = range(-grid.RADIUS, grid.RADIUS+1)
WINDOW = tuple((y, x) for y in RANGE for x in RANGE if y or x)
PREFIXES = (2, 4, 8)


def _check(ok):
    if not ok:
        raise ValueError('Invalid stencil evidence')


def _sources():
    return {**design.sources(), **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                                   for m in (design, world)}}


def discover(x, y, prefixes=PREFIXES):
    """A consistent destination must fill on every departure from this origin.

    Only origins with one surviving displacement can certify a direction.
    No number of directions, orientation or cross-command symmetry is supplied.
    """
    _check(x.shape == y.shape and 0 < min(prefixes) <= max(prefixes) <= len(x))
    leave = (x == 1) & (y == 0)
    enter = (x == 0) & (y == 1)
    # Accumulate candidate counts and last surviving index per site, without
    # retaining a full scenes x offsets x rows x columns tensor.
    shape = (len(prefixes), *x.shape[1:])
    counts = np.zeros(shape, 'i4')
    last = np.zeros_like(counts)
    for j, (dy, dx) in enumerate(WINDOW):
        matches = ~leave | np.roll(enter, (-dy, -dx), axis=(1, 2))
        for i, n in enumerate(prefixes):
            ok = matches[:n].all(0)
            counts[i] += ok
            last[i][ok] = j
    out = {}
    for n, count, index in zip(prefixes, counts, last, strict=True):
        evidence = np.bincount(index[count == 1], minlength=len(WINDOW))
        out[n] = {delta: int(v) for delta, v in zip(WINDOW, evidence, strict=True) if v}
    return out


def _ordinary(x, y, offsets):
    leave = (x == 1) & (y == 0)
    enter = (x == 0) & (y == 1)
    votes = [(leave & np.roll(enter, (-dy, -dx), axis=(1, 2))).sum(0) for dy, dx in offsets]
    return np.argmax(votes, axis=0)


def _probe(graph, bit, offsets, observe, evidence, shuffle=None):
    plan = design.design(offsets)
    x = design.boards(plan, shuffle)
    y = observe(x)
    evidence.extend((x, y))
    labels, uncertain = design.decode(graph, x, y, offsets, bit)
    return design.indices(offsets, labels), list(plan), uncertain


def _calibrate(graph, bit, seed, witnesses, observe):
    # A world with no certified direction still contributes a forecast. In
    # that case use a fixed default and count the failed discovery explicitly.
    offsets = tuple(sorted(witnesses)) or WINDOW[:1]
    evidence = []
    idx, plan, unresolved = _probe(graph, bit, offsets, observe, evidence)
    shuffled, _, _ = _probe(graph, bit, offsets, observe, evidence, [seed, 112010+bit])
    x = patches._scenes(seed, 112020+bit, plan[0])
    y = observe(x)
    ordinary = design.indices(offsets, _ordinary(x, y, offsets))
    return [idx, shuffled, ordinary], plan, unresolved, grid._hash(*evidence, x, y)


def forecast(graph, routes, start, cmds):
    path = np.empty((len(cmds)+1, 2, N, N), 'u1')
    path[0] = start
    for t, cmd in enumerate(cmds):
        for j, bit in enumerate((int(cmd), 1-int(cmd))):
            path[t+1, j] = design.predict(graph, path[t, j], routes[bit], bit)
    path.setflags(write=False)
    return path


def _trial(seed, graph):
    stencils = world.draw(seed)
    source, target = patches._field(seed), patches._field(seed+50000)
    inputs, actions, routes = [], [], [[] for _ in METHODS]
    for bit, truth in enumerate(stencils):
        x = patches._scenes(seed, 112002+bit, max(PREFIXES))
        y = world.step(x, source, truth)
        inputs.extend([x, y])
        series = discover(x, y)
        def observe(before):
            return world.step(before, target, truth)
        inferred, plan, unresolved, data = _calibrate(
            graph, bit, seed, series[max(PREFIXES)], observe)
        # Only the diagnostic gets the unordered true stencil. The last
        # condition gets all true links. Neither contributes to discovery.
        supplied, oracle_plan, _ = _probe(graph, bit, sorted(truth), observe, inputs)
        known = design.indices(truth, target)
        for out, idx in zip(routes, [*inferred, supplied, known], strict=True):
            out.append(idx)
        actions.append(dict(
            truth=[list(delta) for delta in truth], plan=plan, supplied_plan=oracle_plan,
            evidence=data, uncertain=unresolved,
            witnesses={str(n): [[dy, dx, v] for (dy, dx), v in series[n].items()]
                       for n in PREFIXES},
            recovered=[set(series[n]) == set(truth) for n in PREFIXES]))
    start = patches._scenes(seed, 112030, 1)[0]
    cmds = np.random.default_rng([seed, 112031]).integers(2, size=patches.STEPS, dtype='u1')
    paths = [forecast(graph, r, start, cmds) for r in routes]
    maps = np.asarray(routes, dtype='<i4')
    return dict(actions=actions, inputs=grid._hash(*inputs, start, cmds), maps=grid._hash(maps),
                mistakes=(maps != maps[-1]).sum((1, 2)).tolist(),
                **world.score(target, stencils, start, cmds, paths))


def run(seed, pilot=False):
    graph = design.frozen()
    n = 2 if pilot else 24
    worlds = [_trial(seed+i, graph) for i in range(n)]
    stats = design.summarize(worlds, METHODS)
    actions = [a for w in worlds for a in w['actions']]
    recovered = {str(k): sum(a['recovered'][j] for a in actions) for j, k in enumerate(PREFIXES)}
    panels = [a['plan'][0] for a in actions]
    budget = dict(source=max(PREFIXES), target=sum(panels), mean=float(np.mean(panels)),
                  histogram=dict(Counter(map(str, panels))))
    uncertain = sum(a['uncertain'] for a in actions)
    main, paired = stats['scores']['discovered'], stats['paired']
    retention = paired['supplied']['boundary']
    decision = dict(
        exposure=stats['activity'] >= .05 and min(stats['crossings'], stats['collisions']) >= 50*n,
        directions=recovered[str(max(PREFIXES))] == 2*n,
        budget=budget['mean'] <= 6,
        discovery=main['incorrect_links'] == uncertain == 0,
        paths=main['exact_paths'] >= .95*2*n,
        motion=min(main[m] for m in patches.METRICS) >= .98,
        advantage=all(paired[k][m]['supported'] for k in ('shuffled', 'ordinary')
                      for m in ('boundary', 'crossing', 'collision')),
        retention=retention['gain']-2*retention['se'] > -.01)
    decision['passed'] = all(decision.values())
    return dict(seed=seed, pilot=pilot, sources=_sources(), methods=list(METHODS), worlds=worlds,
                digest=shared_run.digest(worlds), recovered=recovered, budget=budget,
                uncertain=uncertain, decision=decision, **stats)


def verify(r):
    _check(r == run(r['seed'], r['pilot']))
