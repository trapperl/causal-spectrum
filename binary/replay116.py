"""116 post-score checks. Replay the target by flat destination counts.

The counterexamples allow arbitrary assignments of the shared material labels.
Neither a chart of layout regions nor a spatial smoothness prior is assumed.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import ambiguity115
import replay_repair115 as check
import scope_patches as patches
import scope_questions as questions


SITES = check.SITES


def _mask(encoded):
    x = np.unpackbits(np.frombuffer(bytes.fromhex(encoded), dtype='u1'))
    if x.size != SITES.size:
        raise ValueError('Invalid site mask')
    return x


def _transition(field, dest, x, digest):
    y, counts = check._step(x, dest[field, SITES])
    if sha256(x.tobytes()+y.tobytes()).hexdigest() != digest:
        raise ValueError('Target transition mismatch')
    return x, y, dest, counts


def _calibration(field, action):
    truth = tuple(map(tuple, action['truth']))
    known = tuple(map(tuple, action['known']))
    if len(set(truth)) != 3 or not set(known) <= set(truth):
        raise ValueError('Invalid directions')
    site = action['site']
    if site is not None and not 0 <= site < SITES.size:
        raise ValueError('Invalid isolated site')
    answer = None if site is None else list(truth[field[site]])
    if action['answer'] != answer:
        raise ValueError('Isolated answer mismatch')
    x = questions.four_boards(known).reshape(4, -1)
    if not (x.sum(0) == 1).all():
        raise ValueError('Expected one panel per origin')
    return _transition(field, check._addresses(truth), x, action['calibration'])


def _blocked(x, dest):
    # A missing origin sends nothing. Otherwise its proposal is harmless
    # whenever the destination was occupied *before* this synchronous step.
    return ((x[:, None, :] != 1) | (x[:, dest] != 0)).all(0)


def _packing(options, field, dest):
    """Count disjoint triples of independently flippable origins.

    A triple contains a site and BOTH its candidate destinations for this
    command. If any member lacks a grain, its label stays hidden. If all
    three send, both destinations are blocked, hiding the first site's label.
    Disjoint triples thus give distinct surviving bits on ANY one board.
    """
    independent = options.any(0)
    used = set()
    count = 0
    for label, site in np.argwhere(options):
        old, new = dest[field[site], site], dest[label, site]
        if independent[old] and independent[new] and used.isdisjoint((site, old, new)):
            used.update((site, old, new))
            count += 1
    return count


def _verify_flips(options, field, panels):
    # Replay a simultaneous change at every witness as a cross-check.
    # Independence itself follows from the blocked-or-absent condition.
    sites = options.any(0)
    if sites.any():
        other = field.copy()
        other[sites] = options[:, sites].argmax(0)
        for x, y, dest, _ in panels:
            if not np.array_equal(y, check._step(x, dest[other, SITES])[0]):
                raise ValueError('Invalid simultaneous flip')
    return sites


def _world(seed, w, methods):
    field = patches._field(seed+50000).ravel()
    if w['group'] == 'scrambled':
        field = np.random.default_rng([seed, 116002]).permutation(field)
    if len(w['actions']) != 2 or set(methods) != set(w['probes']) or set(methods) != set(w['open']):
        raise ValueError('Missing command or policy')
    data = [_calibration(field, a) for a in w['actions']]
    if sha256(ambiguity115._paths(seed, field, data)).hexdigest() != w['truth']:
        raise ValueError('Reference paths disagree')

    allowed = np.logical_and.reduce([_blocked(x, dest) for x, _, dest, _ in data])
    allowed[:, [a['site'] for a in w['actions'] if a['site'] is not None]] = False
    options = allowed & allowed[field, SITES]
    options[field, SITES] = False
    independent = _verify_flips(options, field, data)
    packing = [_packing(options, field, dest) for _, _, dest, _ in data]
    after, marked = {}, {}
    for name in methods:
        probe = w['probes'][name]
        sites = independent
        if probe is not None:
            x = _mask(probe['x'])[None]
            if probe['bit'] not in (0, 1) or int(x.sum()) != probe['grains']:
                raise ValueError('Invalid probe')
            dest = data[probe['bit']][2]
            panel = _transition(field, dest, x, probe['xy'])
            blocked = _blocked(x, dest)
            survivors = options & blocked & blocked[field, SITES]
            sites = _verify_flips(survivors, field, [*data, panel])
            if sites.sum() < packing[probe['bit']]:
                raise ValueError('Contradiction to disjoint triples')
        after[name] = int(sites.sum())
        marked[name] = int((sites & (_mask(w['open'][name]) == 0)).sum())
    return dict(seed=seed, independent=int(independent.sum()), packing=packing,
                after=after, marked_certain=marked)


def audit(record):
    r = record['result']
    if (record['study'] != 116 or r['seed'] != (15400116 if r['pilot'] else 21600000)
            or check._digest(r) != record['sha256'] or check._digest(r['worlds']) != r['digest']
            or not r['worlds'] or not r['methods']):
        raise ValueError('Expected a 116 record')
    groups, witnesses = {}, []
    for i, w in enumerate(r['worlds']):
        row = _world(r['seed']+i, w, r['methods'])
        g = groups.setdefault(w['group'], dict(worlds=0, independent=0, ambiguous_worlds=0,
                                              one_board_min_sites=0, one_board_impossible_worlds=0,
                                              methods={}))
        g['worlds'] += 1
        g['independent'] += row['independent']
        g['ambiguous_worlds'] += int(row['independent'] > 0)
        g['one_board_min_sites'] += min(row['packing'])
        g['one_board_impossible_worlds'] += int(min(row['packing']) > 0)
        if row['independent']:
            witnesses.append(row)
        for name, probe in w['probes'].items():
            m = g['methods'].setdefault(name, dict(boards=0, grains=0, independent_after=0,
                                                  still_ambiguous_worlds=0, marked_certain=0))
            m['boards'] += int(probe is not None)
            m['grains'] += 0 if probe is None else probe['grains']
            m['independent_after'] += row['after'][name]
            m['still_ambiguous_worlds'] += int(row['after'][name] > 0)
            m['marked_certain'] += row['marked_certain'][name]
    return dict(pilot=r['pilot'], paths_checked=2*len(r['worlds']), groups=groups,
                witnesses=witnesses)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]/'results/116-observe'
    print(json.dumps([audit(json.loads((root/name).read_bytes()))
                      for name in ('pilot.json', 'summary.json')], sort_keys=True))
