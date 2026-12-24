"""113. Test the entire 16-panel tail of 112 with balanced groups of residues."""
from hashlib import sha256
from itertools import combinations, product
from math import gcd
from pathlib import Path

import numpy as np

import extend_inputs as grid
import scope_design as design
import scope_patches as patches
import scope_stencil as stencil
import shared_run
import stencil_audit
import stencil_world as world


N = world.N
METHODS = ('buckets', 'shuffled', 'cyclic', 'known')


def _check(ok):
    if not ok:
        raise ValueError('Invalid bucket evidence')


def _sources():
    return {**stencil._sources(), **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                                    for m in (stencil, stencil_audit)}}


def hard_cases(seed):
    """Select by geometry alone, before generating layouts or observations."""
    window = stencil.WINDOW
    triples = combinations(range(len(window)), 3)
    for k in (3, 4, 6, 8, 12):
        table = stencil_audit.masks(window, k)
        triples = [t for t in triples if not stencil_audit.possible(table, *t)]
    _check(len(triples) == 312)
    rng = np.random.default_rng([seed, 113001])
    return [tuple(window[i] for i in rng.permutation(triples[j]))
            for j in rng.permutation(len(triples))]


def plan(offsets):
    """Return (panel count, modulus, row coefficient, column coefficient)."""
    _check(0 < len(offsets) <= 3)
    for k, modulus in ((3, 3), (4, N)):
        width = modulus//k
        for a, b in product(range(modulus), repeat=2):
            if width % gcd(a, b, modulus):
                continue
            r = [(a*y+b*x) % modulus for y, x in offsets]
            if all(width <= abs(u-v) <= modulus-width for u, v in combinations(r, 2)):
                return k, modulus, a, b
    raise ValueError('No balanced projection')


def panels(spec, shuffle=None):
    k, modulus, a, b = spec
    y, x = np.indices((N, N))
    label = ((a*y+b*x) % modulus)//(modulus//k)
    if shuffle is not None:
        label = np.random.default_rng(shuffle).permutation(label.ravel()).reshape(N, N)
    return (label == np.arange(k)[:, None, None]).astype('u1')


def _calibrate(graph, bit, seed, found, observe):
    offsets = tuple(sorted(found)) or stencil.WINDOW[:1]
    spec = plan(offsets)
    cyclic = design.design(offsets)
    data, maps, counts = [], [], []
    for x in (panels(spec), panels(spec, [seed, 113010+bit]), design.boards(cyclic)):
        y = observe(x)
        data.extend((x, y))
        labels, count = design.decode(graph, x, y, offsets, bit)
        maps.append(design.indices(offsets, labels))
        counts.append(count)
    return maps, dict(plan=list(spec), cyclic=list(cyclic), uncertain=counts,
                      calibration=grid._hash(*data))


def _trial(seed, graph, stencils):
    source, target = patches._field(seed), patches._field(seed+50000)
    inputs, actions, routes = [], [], [[] for _ in METHODS]
    for bit, truth in enumerate(stencils):
        x = patches._scenes(seed, 113002+bit, 8)
        y = world.step(x, source, truth)
        inputs.extend((x, y))
        found = stencil.discover(x, y, (8,))[8]
        def observe(before):
            return world.step(before, target, truth)
        inferred, record = _calibrate(graph, bit, seed, found, observe)
        known = design.indices(truth, target)
        for method, idx in zip(routes, [*inferred, known], strict=True):
            method.append(idx)
        actions.append(dict(truth=[list(d) for d in truth], recovered=set(found) == set(truth),
                            witnesses=[[dy, dx, v] for (dy, dx), v in found.items()], **record))
    start = patches._scenes(seed, 113020, 1)[0]
    cmds = np.random.default_rng([seed, 113021]).integers(2, size=world.STEPS, dtype='u1')
    paths = [stencil.forecast(graph, m, start, cmds) for m in routes]
    maps = np.asarray(routes, dtype='<i4')
    return dict(actions=actions, inputs=grid._hash(*inputs, start, cmds), maps=grid._hash(maps),
                mistakes=(maps != maps[-1]).sum((1, 2)).tolist(),
                **world.score(target, stencils, start, cmds, paths))


def run(seed, pilot=False):
    graph = design.frozen()
    cases = hard_cases(seed)
    n = 2 if pilot else len(cases)//2
    worlds = [_trial(seed+i, graph, cases[2*i:2*i+2]) for i in range(n)]
    stats = design.summarize(worlds, METHODS)
    actions = [a for w in worlds for a in w['actions']]
    recovered = sum(a['recovered'] for a in actions)
    budget = {key: sum(a[key][0] for a in actions) for key in ('plan', 'cyclic')}
    uncertain = sum(a['uncertain'][0] for a in actions)
    main, paired = stats['scores']['buckets'], stats['paired']
    retention = paired['cyclic']['boundary']
    decision = dict(
        exposure=stats['activity'] >= .05 and min(stats['crossings'], stats['collisions']) >= 50*n,
        directions=recovered == 2*n,
        budget=all(a['plan'][0] <= 4 and a['cyclic'][0] == 16 for a in actions),
        discovery=main['incorrect_links'] == uncertain == 0,
        paths=main['exact_paths'] >= .95*2*n,
        motion=min(main[m] for m in patches.METRICS) >= .98,
        advantage=all(paired['shuffled'][m]['supported']
                      for m in ('boundary', 'crossing', 'collision')),
        retention=retention['gain']-2*retention['se'] > -.01)
    decision['passed'] = all(decision.values())
    return dict(seed=seed, pilot=pilot, sources=_sources(), methods=list(METHODS), worlds=worlds,
                digest=shared_run.digest(worlds), recovered=recovered, budget=budget,
                uncertain=uncertain, decision=decision, **stats)


def verify(r):
    _check(r == run(r['seed'], r['pilot']))
