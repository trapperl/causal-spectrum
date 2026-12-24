"""111. Design separated probes and decode even a missing departure with graph 110."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import extend_inputs as grid
import next_hidden
import reach_branch
import scope_patches as patches
import scope_probes as probes
import shared_run


N = patches.N
OFFSETS = tuple((1, dx) for dx in patches.D)
METHODS = ('designed', 'departures', 'shuffled', 'open', 'six')
SOURCE = Path(__file__).resolve().parents[1]/'results/110-probes/summary.json'
ORIGIN = 'b41c7972e59eaf073a317e92ae7fec61b3b448f12770f38cd22cd1879b9d000f'


def _check(ok):
    if not ok:
        raise ValueError('Invalid probe design evidence')


def sources():
    return {**probes._sources(), 'probes': sha256(Path(probes.__file__).read_bytes()).hexdigest(),
            'result_110': ORIGIN}


def frozen():
    row = json.loads(SOURCE.read_bytes())
    _check(row['study'] == 110 and row['sha256'] == shared_run.digest(row['result']) == ORIGIN)
    g = row['result']['graph']
    nodes = np.asarray(g['nodes'], dtype='<u2')
    nodes.setflags(write=False)
    return g['root'], nodes


def design(offsets, require_open=False, n=N):
    """First cyclic coloring with disjoint candidate sets on the torus.

    A shift by d adds its residue to the source color. Equal landing cells
    from distinct same-color sources would require two equal residues.
    """
    _check(len(set(offsets)) == len(offsets) > 0)
    for k in range(len(offsets), n+1):
        if n % k:
            continue
        for a in range(k):
            for b in range(k):
                residues = {(a*dy+b*dx) % k for dy, dx in offsets}
                if len(residues) == len(offsets) and not (require_open and 0 in residues):
                    return k, a, b
    raise ValueError('No separating cyclic coloring found')


def boards(plan, shuffle_seed=None, n=N):
    k, a, b = plan
    y, x = np.indices((n, n))
    color = (a*y+b*x) % k
    if shuffle_seed is not None:
        color = np.random.default_rng(shuffle_seed).permutation(color.ravel()).reshape(n, n)
    return (color == np.arange(k)[:, None, None]).astype('u1')


def indices(offsets, labels):
    """Map per-cell indices in an ordered displacement list to flat addresses."""
    dy, dx = np.asarray(offsets, dtype=int)[labels].transpose(2, 0, 1)
    y, x = np.indices(labels.shape)
    return (((y+dy) % N)*N+(x+dx) % N).ravel()


def predict(graph, x, idx, bit):
    features = patches._features(x, idx, bit)
    out = reach_branch.apply(graph, features.__getitem__)
    return np.broadcast_to(out, (x.size,)).reshape(x.shape)


def _signature(x, y, offsets):
    # Record what happened at the source and which *empty* sites filled.
    # Each source is present on one board. An already occupied target may
    # itself move, so its final state cannot be used as evidence of arrival.
    moved = (x == 1) & (y == 0)
    filled = (x == 0) & (y == 1)
    events = [moved.any(0)]
    for dy, dx in offsets:
        arrivals = np.roll(filled, (-dy, -dx), axis=(1, 2))
        events.append(((x == 1) & arrivals).any(0))
    return np.stack(events)


def decode(graph, x, y, offsets, bit):
    """Match observed signatures to one frozen-model prediction per direction.

    Within a separated panel, only this source can fill its candidate sites.
    Use the same nearest-signature rule on shuffled panels as a control.
    """
    _check(x.shape == y.shape and (x.sum(0) == 1).all() and (x <= 1).all())
    observed = _signature(x, y, offsets)
    costs = []
    for offset in offsets:
        idx = indices([offset], np.zeros((N, N), dtype='u1'))
        simulated = predict(graph, x, idx, bit)
        costs.append((_signature(x, simulated, offsets) != observed).sum(0))
    costs = np.stack(costs)
    uncertain = int(((costs == 0).sum(0) != 1).sum())
    return costs.argmin(0).astype('u1'), uncertain


def _trial(seed, graph, plans):
    layout = patches._field(seed)
    panel = boards(plans['designed'])
    shuffled = boards(plans['designed'], [seed, 111001])
    opened = boards(plans['open'])
    six = probes.probes(seed)
    maps = {name: [] for name in METHODS}
    stationary = 0
    uncertain = {name: 0 for name in ('designed', 'shuffled', 'open')}
    evidence = []
    for bit in (0, 1):
        for name, x in [('designed', panel), ('shuffled', shuffled), ('open', opened)]:
            y = patches._true(x, layout, bit)[0]
            evidence.extend([x, y])
            labels, count = decode(graph, x, y, OFFSETS, bit)
            maps[name].append(labels)
            uncertain[name] += count
            if name == 'designed':
                stationary += int(((x == 1) & (y == 1)).sum())
                maps['departures'].append(patches._infer(x, y))
        y = patches._true(six, layout, bit)[0]
        evidence.extend([six, y])
        maps['six'].append(patches._infer(six, y))
    links = [np.stack(maps[name]) for name in METHODS]
    start = patches._scenes(seed, 111002, 1)[0]
    cmds = np.random.default_rng([seed, 111003]).integers(2, size=patches.STEPS, dtype='u1')
    paths = [patches._forecast(graph, m, start, cmds) for m in links]
    _check(len(paths) == len(patches.METHODS) and all(not p.flags.writeable for p in paths))
    truth = np.stack([2-layout, layout])
    return dict(inputs=grid._hash(*evidence, start, cmds), maps=grid._hash(*links),
                mistakes=[int((m != truth).sum()) for m in links], stationary=stationary,
                uncertain=uncertain, **patches._score(layout, start, cmds, paths))


def summarize(worlds, methods):
    """Average rates across independent worlds, keeping paired paths together."""
    n = len(worlds)
    counts = np.asarray([w['counts'] for w in worlds])
    errors = np.asarray([w['errors'] for w in worlds])
    misses = np.asarray([w['mistakes'] for w in worlds])
    _check(counts.shape == (n, len(methods), 5, 2) and errors.shape == (n, len(methods), 2)
           and misses.shape == (n, len(methods)) and 0 <= misses.min() <= misses.max() <= 2*N*N
           and 0 <= errors.min() <= errors.max() <= N*N*patches.STEPS)
    hits, total = counts[..., 0], counts[..., 1]
    _check(0 <= hits.min() and (hits <= total).all() and total.min() > 0
           and total.max() <= 2*N*N*patches.STEPS and total[:, :, 4].max() <= 2*N*N
           and (total[:, :, 2:4] == total[:, :1, 2:4]).all())
    rates = hits/total
    scores, paired = {}, {}
    for i, name in enumerate(methods):
        scores[name] = dict(zip(patches.METRICS, rates[:, i].mean(0).tolist(), strict=True),
                            incorrect_links=int(misses[:, i].sum()),
                            link_accuracy=float(1-misses[:, i].mean()/(2*N*N)),
                            exact_paths=int((errors[:, i] == 0).sum()))
        if i:
            paired[name] = {m: next_hidden._paired(rates[:, 0, j]-rates[:, i, j])
                            for j, m in enumerate(patches.METRICS)}
    crossing, collision = total[:, 0, 2:4].sum(0).tolist()
    activity = sum(w['activity'] for w in worlds)/(n*2*N*N*patches.STEPS)
    return dict(scores=scores, paired=paired, links=n*2*N*N, activity=activity,
                crossings=crossing, collisions=collision)


def run(seed, pilot=False):
    graph = frozen()
    plans = dict(designed=list(design(OFFSETS)), open=list(design(OFFSETS, True)))
    n = 2 if pilot else 24
    worlds = [_trial(seed+i, graph, plans) for i in range(n)]
    stats = summarize(worlds, METHODS)
    stationary = sum(w['stationary'] for w in worlds)
    uncertain = {m: sum(w['uncertain'][m] for w in worlds) for m in worlds[0]['uncertain']}
    main, paired = stats['scores']['designed'], stats['paired']
    decision = dict(
        exposure=stats['activity'] >= .05 and min(stats['crossings'], stats['collisions']) >= 50*n,
        budget=plans['designed'][0] <= 3 and plans['open'][0] <= 4,
        discovery=main['incorrect_links'] == uncertain['designed'] == 0 and stationary > 0,
        paths=main['exact_paths'] >= .95*2*n,
        motion=min(main[m] for m in patches.METRICS) >= .98,
        advantage=all(paired[k][m]['supported'] for k in ('shuffled', 'departures')
                      for m in ('boundary', 'crossing', 'collision')),
        retention=all(paired[k]['boundary']['gain']-2*paired[k]['boundary']['se'] > -.01
                      for k in ('open', 'six')))
    decision['passed'] = all(decision.values())
    return dict(seed=seed, pilot=pilot, sources=sources(), methods=list(METHODS), plans=plans,
                worlds=worlds, digest=shared_run.digest(worlds), stationary=stationary,
                uncertain=uncertain, decision=decision, **stats)


def verify(r):
    # Replay calibration and every forecast from the frozen graph, without refitting.
    _check(r == run(r['seed'], r['pilot']))
