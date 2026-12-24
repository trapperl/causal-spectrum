"""Independent checks of experiment 119 using flat proposal counts.

Rebuild the calibrated classes and all target-compatible assignments without
using the transfer rule, fitted graph or planner. Check each queried board
and the actual outcomes of the selected long programs.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np

import replay118 as previous
import replay_repair115 as flat


SITES = flat.SITES
WINDOW = tuple((r, c) for r in range(-6, 7) for c in range(-6, 7) if r or c)
ADDRESSES = dict(zip(WINDOW, flat._addresses(WINDOW), strict=True))
DEPTH = 24


def _offsets(action):
    observed = set(map(tuple, action['known']))
    if action['answer'] is not None:
        observed.add(tuple(action['answer']))
    return sorted(observed)


def _calibration(seed, b, action, field):
    # Two target classes can share a displacement in this study.
    known = tuple(map(tuple, action['known']))
    truth = tuple(map(tuple, action['truth']))
    if len(truth) != 3 or not set(known) <= set(truth) <= set(WINDOW):
        raise ValueError('Invalid calibration displacements')
    x = flat.questions.four_boards(known).reshape(4, -1)
    dest = flat._addresses(truth)
    routes = dest[field, SITES]
    y, counts = flat._step(x, routes)
    if sha256(x.tobytes()+y.tobytes()).hexdigest() != action['calibration']:
        raise ValueError('Calibration response disagrees')
    baseline, *flags = flat._decode(x, y, known)
    error = flat._step(x, baseline)[0] != y
    site = None
    if error.any() and action['source_site'] is None:
        site = flat._queries(seed, b, *flags, error.any(0))[0]
    answer = None if site is None else list(truth[field[site]])
    if int(error.sum()) != action['before'] or site != action['site'] or answer != action['answer']:
        raise ValueError('Calibration trigger or answer disagrees')
    return routes, (x, y, dest, counts)


def _classes(action, panels, actual):
    # Use only measured offsets, observations and the isolated answer.
    offsets = _offsets(action)
    if len(offsets) != 3:
        raise ValueError('Expected three measured displacements on the complete command')
    x, y = panels[:2]
    dest = flat._addresses(offsets)
    ordered = dict(action, truth=list(map(list, offsets)))
    viable, keys, rule = previous._constraints(ordered, (x, y, dest, None))
    support = previous._prune(viable, [(keys, rule)])
    if support is None or not (support.sum(0) == 1).all():
        raise ValueError('Unresolved class in the complete command')
    labels = support.argmax(0)
    if not np.array_equal(dest[labels, SITES], actual):
        raise ValueError('Reconstructed classes disagree with simulator')
    return labels


def _options(action, panels, labels):
    """Try all 1,002 ordered triples, including both repeated-move cases."""
    x, y = panels[:2]
    known = _offsets(action)
    if len(known) != 2:
        raise ValueError('Expected two observed offsets')
    trials = {o for d in WINDOW for o in permutations((*known, d))}
    if len(trials) != 1002:
        raise ValueError('Missing target-only assignments')
    possible = {}
    for triple in trials:
        routes = np.stack([ADDRESSES[d] for d in triple])[labels, SITES]
        if np.array_equal(flat._step(x, routes)[0], y):
            possible[triple] = routes
    return possible


def _arm(name, arm, score, options, truth):
    prior = arm['prior']
    allowed = set(range(len(options)))
    if (not prior or len(set(prior)) != len(prior) or not set(prior) <= allowed
            or (name != 'trust' and set(prior) != allowed)):
        raise ValueError('Invalid initial alternatives')
    if len(arm['queries']) > 2:
        raise ValueError('Too many query boards')
    live = list(prior)
    for query in arm['queries']:
        sites = query['sites']
        if (not sites or len(sites) > (2 if name == 'pair' else 1)
                or len(set(sites)) != len(sites) or len(live) <= 1
                or any(type(i) is not int or not 0 <= i < len(SITES) for i in sites)):
            raise ValueError('Invalid query sites')
        x = np.zeros((1, len(SITES)), 'u1')
        x[0, sites] = 1
        y = flat._step(x, truth)[0]
        if sha256(x.tobytes()+y.tobytes()).hexdigest() != query['xy']:
            raise ValueError('Measured query response disagrees')
        bins = defaultdict(list)
        for i in live:
            response = flat._step(x, options[i])[0]
            bins[sha256(x.tobytes()+response.tobytes()).hexdigest()].append(i)
        kept = bins.get(query['xy'], [])
        if (query['before'] != len(live) or query['after'] != len(kept)
                or query['patterns'] != len(bins) or query['outcomes'] != bins
                or query['worst'] != max(map(len, bins.values()))):
            raise ValueError('Counterfactual response partition disagrees')
        live = kept
    choice = arm['choice']
    if (choice != (live[0] if live else 0) or arm['survivors'] != live
            or arm['certified'] != (len(live) == 1)):
        raise ValueError('Invalid final hypothesis')
    wrong = int((options[choice] != truth).sum())
    if wrong != score['wrong'] or score['false'] != (wrong if len(live) == 1 else 0):
        raise ValueError('Link score or certification disagrees')
    return dict(queries=len(arm['queries']), grains=sum(len(q['sites']) for q in arm['queries']),
                certified=int(len(live) == 1), exact=int(wrong == 0),
                wrong=wrong, false=score['false'])


def _inquiry(w, panels, routes):
    inquiry = w['inquiry']
    b = inquiry['command']
    if b not in (0, 1) or set(inquiry['arms']) != {'safe', 'target', 'pair', 'trust'}:
        raise ValueError('Incomplete inquiry record')
    labels = _classes(w['actions'][1-b], panels[1-b], routes[1-b])
    candidates = _options(w['actions'][b], panels[b], labels)
    recorded = [tuple(map(tuple, option)) for option in inquiry['options']]
    if len(recorded) != len(candidates) or set(recorded) != candidates.keys():
        raise ValueError('Target alternatives missing, duplicated or spurious')
    options = [candidates[o] for o in recorded]
    if not any(np.array_equal(r, routes[b]) for r in options):
        raise ValueError('True map absent from target-only support')
    scores = {k: _arm(k, arm, w['scores'][k], options, routes[b])
              for k, arm in inquiry['arms'].items()}
    models = {}
    for name, arm in inquiry['arms'].items():
        recovered = list(routes)
        recovered[b] = options[arm['choice']]
        models[name] = np.stack(recovered)
        if (arm['certified'] != w['scores'][name]['certified']
                or [len(q['sites']) for q in arm['queries']] != w['scores'][name]['panels']):
            raise ValueError('Incorrect reported probe cost or certification')
    # The previous method keeps its original reconstruction on the silent
    # command. It uses the full command's pinned solution after an alarm.
    prior = [flat._decode(*p[:2], a['known'])[0]
             for p, a in zip(panels, w['actions'], strict=True)]
    if w['actions'][1-b]['before'] > 0:
        prior[1-b] = routes[1-b]
    models['prior'] = np.stack(prior)
    for name, model in models.items():
        score = w['scores'][name]
        if (sha256(model.astype('<i4')).hexdigest() != score['routes']
                or int((model != routes).sum()) != score['wrong']):
            raise ValueError('Recovered route table disagrees')
    return len(options), scores, models


def _endpoint(start, routes, word):
    if type(word) is not int or not 0 <= word < (1 << DEPTH):
        raise ValueError('Invalid long command word')
    row = start.reshape(1, -1)
    for i in reversed(range(DEPTH)):
        row = flat._step(row, routes[(word >> i) & 1])[0]
    return row


def _goals(seed, long, routes, models):
    start = flat.patches._scenes(seed, 119101, 1)[0]
    requested = int(np.random.default_rng([seed, 119102]).integers(1 << DEPTH))
    goal = _endpoint(start, routes, requested)
    if (long['depth'] != DEPTH or requested != long['requested']
            or sha256(start).hexdigest() != long['start']
            or sha256(goal).hexdigest() != long['goal'] or not long['scores']):
        raise ValueError('Long goal mismatch')
    hits = {}
    for name, score in long['scores'].items():
        outcome = _endpoint(start, routes, score['chosen'])
        error = int((outcome != goal).sum())
        if (error != score['error'] or (error == 0) != score['reached']
                or (score['chosen'] == requested) != score['original']):
            raise ValueError('Actual long outcome disagrees')
        key = 'prior' if name == 'prior' else 'safe'
        if key in models:
            forecast = _endpoint(start, models[key], score['chosen'])
            if (sha256(forecast).hexdigest() != score['prediction']
                    or int((forecast != goal).sum()) != score['expected_error']
                    or int((forecast != outcome).sum()) != score['model_error']):
                raise ValueError('Long prediction or reported errors disagree')
        hits[name] = int(error == 0)
    return hits


def audit(record):
    r = record['result']
    if (record['study'] != 119 or r['seed'] != (15400119 if r['pilot'] else 21900000)
            or not r['worlds'] or flat._digest(r) != record['sha256']
            or flat._digest(r['worlds']) != r['digest']):
        raise ValueError('Expected an intact 119 study')
    groups = {}
    for i, w in enumerate(r['worlds']):
        seed = r['seed']+i
        field = flat.patches._field(seed+50000).ravel()
        if w['group'] == 'shuffled':
            field = np.random.default_rng([seed, 117002]).permutation(field)
        if len(w['actions']) != 2:
            raise ValueError('Expected two commands')
        routes, panels = zip(*[_calibration(seed, b, a, field)
                               for b, a in enumerate(w['actions'])], strict=True)
        row = groups.setdefault(w['group'], dict(worlds=0, inquiries=0, alternatives=0,
                                                 arms=defaultdict(Counter), goals=Counter()))
        row['worlds'] += 1
        models = {}
        if w['inquiry'] is not None:
            count, scores, models = _inquiry(w, panels, routes)
            row['inquiries'] += 1
            row['alternatives'] += count
            for k, v in scores.items():
                row['arms'][k].update(v)
        else:
            # An exact fallback claim can be verified against the route hash.
            for name in ('safe', 'prior'):
                score = w['scores'][name]
                if score['wrong'] == 0:
                    if sha256(np.stack(routes).astype('<i4')).hexdigest() != score['routes']:
                        raise ValueError('Incorrect claim of exact fallback routes')
                    models[name] = routes
        row['goals'].update(_goals(seed, w['long'], routes, models))
    return dict(pilot=r['pilot'], groups=groups)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]/'results/119-counter'
    print(json.dumps([audit(json.loads((root/name).read_bytes()))
                      for name in ('pilot.json', 'summary.json')], sort_keys=True))
