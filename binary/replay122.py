"""Independent audit of 122's recorded rankings, protected choices and work.

Rerunning the study recomputes the intermediate scores. This audit instead
decodes the permutations, checks log ranks on identical candidate sets and
executes words by counting flat proposals. For exact maps it also verifies
all terminal rankings, including ties below the selected word.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import replay120 as prior
from replay121 import _decode
import replay_repair115 as flat
import scope_counter as previous


ARMS = ('log', 'floor', 'local', 'kept', 'learned')
DEPTHS = prior.DEPTHS


def _trace(name, score, depth, requested, seen):
    if (name not in ARMS or len(score['orders']) != depth
            or len(score['log_orders']) != depth):
        raise ValueError('Unknown policy or missing depth')
    kept, parents = [], [0]
    saved = cut = 0
    for t, (own, log) in enumerate(zip(score['orders'], score['log_orders'], strict=True), 1):
        children = tuple(2*w+b for w in sorted(parents) for b in (0, 1))
        ranked = _decode(own, children)
        baseline = _decode(log, children)
        if seen.setdefault((t, children), log) != log or (name == 'log' and own != log):
            raise ValueError('Inconsistent log ranking on the same children')
        if t == depth and ranked != baseline:
            raise ValueError('Expected a common terminal ranking')
        parents = ranked[:8]
        prefix = requested >> (depth-t)
        saved += prefix in parents and prefix not in baseline[:8]
        cut += prefix not in parents and prefix in baseline[:8]
        kept.append(parents)
    if (score['saved'], score['cut']) != (saved, cut):
        raise ValueError('Incorrect count of retained or displaced prefixes')
    return dict(score, kept=kept), ranked


def _protected(task, checked):
    """Use only predicted error to select a plan, then score against the goal."""
    baseline = checked['log']
    expected = {k: s['expected_error'] for k, s in task['scores'].items()}
    if any(type(e) is not int or not 0 <= e <= flat.N**2 for e in expected.values()):
        raise ValueError('Invalid predicted error')
    choices = {k: k if expected[k] < expected['log'] else 'log' for k in ARMS[1:]}
    if choices != task['selected']:
        raise ValueError('Protected choice disagrees with forecasts')
    retry = int(expected['log'] > 0)
    results = {}
    for k, selected in choices.items():
        actual = checked[selected]
        work = {field: baseline[field]+retry*checked[k][field]
                for field in ('transitions', 'estimates')}
        updates = work['transitions'] + work['estimates']
        if updates != (1+retry)*prior._budget(task['depth']):
            raise ValueError('Incorrect second-pass work')
        results[k] = dict(reached=actual['reached'], error=actual['error'],
                          gains=int(actual['reached'] > baseline['reached']),
                          regressions=int(actual['reached'] < baseline['reached']),
                          retries=retry, replaced=int(selected != 'log'),
                          updates=updates, **work)
    return results


def _task(task, start, routes, full_word, exact):
    if set(task['scores']) != set(ARMS):
        raise ValueError('Missing or unexpected policy')
    seen, expanded, leaves = {}, {}, {}
    depth = task['depth']
    for name, score in task['scores'].items():
        expanded[name], leaves[name] = _trace(name, score, depth, task['requested'], seen)
    checked = prior._task(dict(task, scores=expanded), start, routes, full_word, exact)
    if exact:
        goal = prior._endpoint(start, routes, depth, task['requested'])
        errors = {}
        for words in leaves.values():
            for word in words:
                if word not in errors:
                    board = prior._endpoint(start, routes, depth, word)
                    errors[word] = int((board != goal).sum())
            if words != sorted(words, key=lambda w: (errors[w], w)):
                raise ValueError('Incorrect Hamming ranking or tie break')
    for name, result in checked.items():
        baseline = checked['log']['reached']
        result.update(saved=expanded[name]['saved'], cut=expanded[name]['cut'],
                      gains=int(result['reached'] > baseline),
                      regressions=int(result['reached'] < baseline),
                      updates=result['transitions']+result['estimates'])
    protected = _protected(task, checked)
    # Inexact maps can invalidate the guarantee. Report any such losses.
    if exact and any(s['regressions'] for s in protected.values()):
        raise ValueError('Protected policy lost an exact success')
    return checked, protected


def audit(record):
    r = record['result']
    seed = 15400122 if r['pilot'] else 22200000
    groups = previous.GROUPS*(2 if r['pilot'] else 20)
    worlds = r['worlds']
    if (record['study'] != 122 or type(r['pilot']) is not bool or r['seed'] != seed
            or len(worlds) != len(groups) or flat._digest(r) != record['sha256']
            or flat._digest(worlds) != r['digest']):
        raise ValueError('Expected an intact study 122')
    totals = {str(d): {name: Counter() for name in ARMS} for d in DEPTHS}
    protected = {str(d): {name: Counter() for name in ARMS[1:]} for d in DEPTHS}
    checked = 0
    for i, (w, group) in enumerate(zip(worlds, groups, strict=True)):
        n = seed+i
        if (w['seed'] != n or w['group'] != group
                or tuple(t['depth'] for t in w['tasks']) != DEPTHS):
            raise ValueError('World or horizon order changed')
        _, truth, field = previous._setting(n, group)
        routes = np.stack([flat._addresses(t)[field.ravel(), flat.SITES] for t in truth])
        exact = sha256(routes.astype('<i4')).hexdigest() == w['routes']
        if not 0 <= w['wrong'] <= routes.size or exact != (w['wrong'] == 0):
            raise ValueError('Route table or exactness disagrees')
        checked += int(exact)
        start = flat.patches._scenes(n, 122101, 1)[0]
        word = int(np.random.default_rng([n, 122102]).integers(1 << 32))
        for task in w['tasks']:
            single, combined = _task(task, start, routes, word, exact)
            for table, values in ((totals, single), (protected, combined)):
                for name, metrics in values.items():
                    table[str(task['depth'])][name].update(metrics)
    return dict(pilot=r['pilot'], worlds=len(worlds), exact_routes=checked,
                programs=len(worlds)*len(DEPTHS)*len(ARMS),
                forecasts_checked=checked*len(DEPTHS)*len(ARMS),
                totals=totals, protected=protected)


if __name__ == '__main__':
    folder = Path(__file__).resolve().parents[1]/'results/122-retain'
    print(json.dumps([audit(json.loads((folder/name).read_bytes()))
                      for name in ('pilot.json', 'summary.json')], sort_keys=True))
