"""Independent audit of 121's recorded rankings and realized outcomes.

Intermediate scores are not recomputed. Decode both orders on each policy's
own parents, then check every retained slot, the resulting work and the
executed word. When the fitted route digest matches the true map we also
check the terminal rankings and forecasts by counting flat proposals.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import replay120 as prior
import replay_repair115 as flat
import scope_counter as previous


ARMS = ('cells', 'log', 'one', 'two', 'near')
DEPTHS = prior.DEPTHS


def _decode(code, words):
    if not isinstance(code, str) or ''.join(sorted(code)) != '0123456789abcdef'[:len(words)]:
        raise ValueError('Expected a permutation of the children')
    return [words[int(c, 16)] for c in code]


def _trace(name, score, depth, requested, seen):
    if name not in ARMS or len(score['ranks']) != depth:
        raise ValueError('Unknown policy or missing depth')
    kept = []
    parents = [0]
    counts = dict(swaps=0, disputes=0, saved=0, cut=0)
    for t, pair in enumerate(score['ranks'], 1):
        children = tuple(2*w+b for w in sorted(parents) for b in (0, 1))
        log, cells = (_decode(code, children) for code in pair)
        if seen.setdefault((t, children), pair) != pair:
            raise ValueError('Different rankings on identical candidates')
        if t == depth and log != cells:
            raise ValueError('Expected one terminal Hamming ranking')
        common = set(log[:8]) & set(cells[:8])
        dispute = len(common) < len(log[:8])
        counts['disputes'] += dispute
        parents = cells[:8] if name == 'cells' else log[:8]
        if dispute and name in ('one', 'two', 'near'):
            additions = [w for w in cells[:8] if w not in common]
            if name == 'near':
                additions = [log[8]]
            elif name == 'one':
                additions = additions[:1]
            else:
                additions = additions[:2]
            losses = [w for w in reversed(log[:8]) if w not in common][:len(additions)]
            parents = [w for w in log[:8] if w not in losses] + additions
            prefix = requested >> (depth-t)
            counts['swaps'] += len(additions)
            counts['saved'] += prefix in additions
            counts['cut'] += prefix in losses
        kept.append(parents)
    if any(score[k] != v for k, v in counts.items()):
        raise ValueError('Dispute or substitution counts disagree')
    return dict(score, kept=kept), log, counts


def _task(task, start, routes, full_word, exact):
    if set(task['scores']) != set(ARMS):
        raise ValueError('Missing or unexpected policy')
    depth = task['depth']
    seen, expanded, leaves, counts = {}, {}, {}, {}
    for name, score in task['scores'].items():
        expanded[name], leaves[name], counts[name] = _trace(
            name, score, depth, task['requested'], seen)
    results = prior._task(dict(task, scores=expanded), start, routes, full_word, exact)
    if exact:
        goal = prior._endpoint(start, routes, depth, task['requested'])
        errors = {}
        for words in leaves.values():
            for w in words:
                if w not in errors:
                    board = prior._endpoint(start, routes, depth, w)
                    errors[w] = int((board != goal).sum())
            if words != sorted(words, key=lambda w: (errors[w], w)):
                raise ValueError('Incorrect Hamming ranking or tie break')
    for name in results:
        results[name].update(counts[name])
    return results


def audit(record):
    r = record['result']
    seed = 15400121 if r['pilot'] else 22100000
    groups = previous.GROUPS*(2 if r['pilot'] else 20)
    worlds = r['worlds']
    if (record['study'] != 121 or r['seed'] != seed or len(worlds) != len(groups)
            or flat._digest(r) != record['sha256'] or flat._digest(worlds) != r['digest']):
        raise ValueError('Expected an intact study 121')
    totals = {str(d): {name: Counter() for name in ARMS} for d in DEPTHS}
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
        start = flat.patches._scenes(n, 121101, 1)[0]
        word = int(np.random.default_rng([n, 121102]).integers(1 << 32))
        for task in w['tasks']:
            for name, scores in _task(task, start, routes, word, exact).items():
                totals[str(task['depth'])][name].update(scores)
    return dict(pilot=r['pilot'], worlds=len(worlds), exact_routes=checked,
                programs=len(worlds)*len(DEPTHS)*len(ARMS),
                forecasts_checked=checked*len(DEPTHS)*len(ARMS), totals=totals)


if __name__ == '__main__':
    folder = Path(__file__).resolve().parents[1]/'results/121-disagreement'
    print(json.dumps([audit(json.loads((folder/name).read_bytes()))
                      for name in ('pilot.json', 'summary.json')], sort_keys=True))
