"""103. Does command-first learning survive unknown jump lengths and a larger board?"""
import re

import numpy as np

import extend_inputs as grid
import next_hidden
import reach_branch as graph
import reach_prune as jump
from scope_core import fit
import shared_run


SIDE, HORIZON = 80, 128
LENGTHS = (1, 2, 3)
# A single seed draws the stride shared across all three path lengths.
# Every signed displacement, including a three-stride landing, fits radius six.
STRIDES = tuple((y, x) for y in range(3) for x in range(-2, 3) if y or x > 0)
METHODS = dict(first2=2, first8=8, first32=32, greedy8=8)
SIZE = 2*SIDE**2


def _check(ok):
    if not ok:
        raise ValueError('Invalid jump length experiment')


def _draw(seed, i):
    rng = np.random.default_rng([seed, 103001, i])
    stride = STRIDES[int(rng.integers(len(STRIDES)))]
    calibration = grid._scenes([seed, i], 103002, 1)
    bits = rng.integers(2, size=16, dtype='u1')
    sequence = np.column_stack([bits, 1-bits]).ravel()
    rate = int(rng.integers(22, 39))
    draws = rng.integers(100, size=(SIDE, SIDE))
    scene = (draws < rate).astype('u1') + 2*(draws >= 96).astype('u1')
    bits = rng.integers(2, size=HORIZON, dtype='u1')
    commands = np.column_stack([bits, 1-bits])
    return stride, calibration, sequence, np.stack([scene, scene]), commands


def _stream(calibration, sequence, law):
    images = [calibration]
    for action in sequence:
        images.append(jump._target(images[-1], action.reshape(1), law))
    frames = np.vstack(images)
    return grid._window(frames[:-1], sequence), frames[1:].ravel()


def _compile(rule):
    # Enumerate small graphs for faster evaluation. Never assume a known stride.
    root, nodes = rule
    cols = tuple(map(int, np.unique(nodes[:, 0])))
    if not cols or len(cols) > 10:
        return rule, graph.step
    key = np.arange(3**len(cols))
    query = {}
    for j in reversed(cols):
        query[j] = (key % 3).astype('u1')
        key //= 3
    lut = graph.apply((root, nodes), query.__getitem__)
    return (cols, lut), graph.prefix_step


def _lock(x, y, seed, scene, commands):
    paths, models = {}, {}
    for name, transitions in METHODS.items():
        limit = transitions*grid.SIDE**2
        rule = fit(x[:limit], y[:limit], seed, first=name != 'greedy8')
        root, nodes = rule
        cooked, predictor = _compile(rule)
        paths[name] = graph.forecast(cooked, scene, commands, predictor)
        models[name] = dict(addresses=np.unique(nodes[:, 0]).tolist(),
                            nbytes=2+nodes.nbytes,
                            model_sha256=grid._hash(np.array([root], '<u2'), nodes),
                            forecast_sha256=grid._hash(paths[name]))
    return paths, models


def _world(seed, i):
    stride, calibration, sequence, scene, commands = _draw(seed, i)
    forecasts, cases = [], []
    for length in LENGTHS:
        x, y = _stream(calibration, sequence, (*stride, length))
        paths, models = _lock(x, y, seed+i, scene, commands)
        forecasts.append(paths)
        cases.append(dict(models=models, training_sha256=grid._hash(x, y)))
    # All lengths and training budgets are locked before any evaluation target.
    for k, paths, case in zip(LENGTHS, forecasts, cases, strict=True):
        truth = graph.forecast((*stride, k), scene, commands,
                               lambda law, x, c: jump._target(x, c, law))
        moving = truth[-1] != truth[-2]
        case.update(truth_sha256=grid._hash(truth), active=int(moving.sum()),
                    first_active=int((scene != truth[0]).sum()))
        for name, path in paths.items():
            right = truth == path
            hit = moving & right[-2] & right[-1]
            union = moving | (path[-2] != path[-1])
            case['models'][name].update(hit=int(hit.sum()), union=int(union.sum()),
                                         errors=(~right).sum((0, 2, 3)).tolist())
    return dict(stride=list(stride), input_sha256=grid._hash(calibration, sequence, scene, commands),
                cases=cases)


def _stats(worlds):
    reports, exact, motion = [], [], []
    for j, length in enumerate(LENGTHS):
        cases = [w['cases'][j] for w in worlds]
        activity = np.array([[c['first_active'], c['active']] for c in cases])
        _check((activity > 0).all() and (activity <= SIZE).all())
        summary = {}
        for name in METHODS:
            entries = [c['models'][name] for c in cases]
            for e, a in zip(entries, activity[:, 1], strict=True):
                _check(0 <= e['hit'] <= a <= e['union'] <= SIZE
                       and len(e['errors']) == 2 and min(e['errors']) >= 0
                       and max(e['errors']) <= HORIZON*SIDE**2
                       and e['nbytes'] >= 2 and e['nbytes'] % 8 == 2
                       and e['addresses'] == sorted(set(e['addresses']))
                       and all(0 <= v <= grid.CMD for v in e['addresses']))
            done = (np.array([e['errors'] for e in entries]) == 0).mean(1)
            iou = np.array([e['hit']/e['union'] for e in entries])
            exact.append(done)
            motion.append(iou)
            summary[name] = dict(exact_paths=int(2*done.sum()), terminal=float(iou.mean()),
                                 total_errors=sum(sum(e['errors']) for e in entries),
                                 bytes_median=float(np.median([e['nbytes'] for e in entries])),
                                 exact_inputs=sum(set(e['addresses']) == set(jump._oracle(
                                     (*w['stride'], length))) for w, e in zip(worlds, entries, strict=True)))
        initial, final = activity.mean(0)/SIZE
        reports.append(dict(length=length, initial_activity=float(initial), final_activity=float(final),
                            methods=summary))
    # The three lengths reuse the same scenes. Average within a world first.
    def compare(rows):
        rates = np.asarray(rows).reshape(len(LENGTHS), len(METHODS), len(worlds)).mean(0)
        return {k:next_hidden._paired(rates[1]-rates[j]) for j, k in enumerate(METHODS)
                if k != 'first8'}
    gains = dict(exact=compare(exact), terminal=compare(motion))
    decision = dict(exposure=all(min(r['initial_activity'], r['final_activity']) >= .05
                                 for r in reports),
                    trajectory=all(r['methods']['first8']['exact_paths'] >= .8*2*len(worlds)
                                   for r in reports),
                    motion=all(r['methods']['first8']['terminal'] >= .98 for r in reports),
                    improvement=gains['exact']['greedy8']['supported'])
    decision['passed'] = all(decision.values())
    return dict(per_length=reports, paired=gains, decision=decision)


def run(seed, pilot=False):
    worlds = [_world(seed, i) for i in range(2 if pilot else 12)]
    return dict(seed=seed, pilot=pilot, worlds=worlds, side=SIDE, steps=HORIZON,
                evidence_sha256=shared_run.digest(worlds), **_stats(worlds))


def verify(r):
    worlds = r['worlds']
    _check(r['side'] == SIDE and r['steps'] == HORIZON
           and r['seed'] == (15400103 if r['pilot'] else 20300000)
           and len(worlds) == (2 if r['pilot'] else 12)
           and r['evidence_sha256'] == shared_run.digest(worlds))
    for i, w in enumerate(worlds):
        stride, *inputs = _draw(r['seed'], i)
        _check(w['stride'] == list(stride) and w['input_sha256'] == grid._hash(*inputs)
               and len(w['cases']) == len(LENGTHS))
        for c in w['cases']:
            _check(set(c['models']) == set(METHODS))
            digests = [c['training_sha256'], c['truth_sha256']]
            for v in c['models'].values():
                digests.extend([v['model_sha256'], v['forecast_sha256']])
            _check(all(re.fullmatch('[0-9a-f]{64}', h) for h in digests))
    for k, value in _stats(worlds).items():
        _check(r[k] == value)
