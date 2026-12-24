"""Independent post-score checks of 127 using flat counts and connected flips.

Reuse the layout generator, calibration, frozen baseline and placement search.
Reconstruct new route maps and scores without the 127 inspector, decoder or
planner. The answer key supplies one solution after predictions are locked.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import numpy as np

import layout125 as layouts
import replay125 as ref
import schedule127
import theorem127


GROUPS = ('blind',)*4+('saturated', 'obstructed')
ARMS = ('frozen', 'shuffle', 'three', 'designed')
FOLDER = Path(__file__).resolve().parents[1]/'results/127-anchor'


def check(ok):
    if not ok:
        raise ValueError('127 replay discrepancy')


def forbidden(pair, row):
    """Minimal monochromatic obstructions, encoded as 48-bit subsets.

    Consecutive origins i, i+(q-p), ... make a path of landing edges.
    Include the occupied endpoints of the path, or a whole cycle by itself.
    """
    p, q = pair
    sets = set()
    for i in range(48):
        x, run = i, 0
        while True:
            run |= 1 << x
            if run & ~row:
                break
            x = (x+q-p) % 48
            if x == i:
                sets.add(run)
                break
            clause = run | (1 << ((i+p) % 48)) | (1 << ((x+p) % 48))
            if not clause & ~row:
                sets.add(clause)
    minimal = []
    for clause in sorted(sets, key=int.bit_count):
        if not any(s & clause == s for s in minimal):
            minimal.append(clause)
    return minimal


@lru_cache(maxsize=64)
def partition(row, shifts, anchor=0):
    """Separate proof search by forbidden subsets, without union-find."""
    def possible(a, b, first, second):
        while True:
            a = [s & ~first for s in a if not s & second]
            b = [s & ~second for s in b if not s & first]
            if 0 in a or 0 in b:
                return False
            if not a or not b:
                return True
            first = second = 0
            for s in a:
                if s.bit_count() == 1:
                    second |= s
            for s in b:
                if s.bit_count() == 1:
                    first |= s
            if first & second:
                return False
            if not (first | second):
                break
        smallest = min(a+b, key=int.bit_count)
        bit = smallest & -smallest
        return possible(a, b, bit, 0) or possible(a, b, 0, bit)

    if anchor and row.bit_count() == 48:
        return False
    a, b = ([s & ~anchor for s in forbidden(pair, row)] for pair in shifts)
    return possible(a, b, int(row == (1 << 48)-1), 0)


def _geometry(c, field, laws, w):
    views, offsets, pins = c[:3]
    sites = np.flatnonzero(field.ravel() < 2)
    pairs, options, shifts = [], [], []
    for b, (v, ds) in enumerate(zip(views, offsets, strict=True)):
        check(set(ds) == set(laws[0][b]) and pins[b] is None)
        # Each vertical origin departs, and all horizontal origins are blocked.
        check(np.array_equal(np.flatnonzero((v.x & v.y).any(0)), sites))
        ids = sorted([i for i, d in enumerate(ds) if not d[0]], key=ds.__getitem__)
        pairs.append(ids)
        options.append(ref.flat._addresses(ds)[ids].T)
        shifts.append([list(ds[i]) for i in ids])
    orders = [[offsets[1].index(law[1][law[0].index(d)]) for d in offsets[0]] for law in laws]
    check(orders[0] != orders[1])
    info = dict(free=len(sites), min_grains=len(sites)+1, log2_maps=len(sites)+1,
                shifts=shifts, orders=sorted(orders, key=lambda p: p[pairs[0][0]] != pairs[1][0]))
    check(info == w['info'])
    return SimpleNamespace(sites=sites, dest=np.stack(options), info=info), orders


def _panels(q, w):
    planned, proof = schedule127.design(q)
    check(w['proof'] == proof)
    shifts = tuple(tuple(dx for _, dx in ds) for ds in q.info['shifts'])
    rows = [sum(1 << int(i % 48) for i in q.sites if i//48 == r) for r in range(48)]
    if proof['reason'] == 'no room for anchor':
        check(all(s.bit_count() in (0, 48) for s in rows))
    elif proof['reason'] == 'no partition':
        check(not partition(rows[proof['row']], shifts))
    elif proof['reason'] == 'no shared site':
        check(not any(partition(rows[i//48], shifts, 1 << (i % 48)) for i in q.sites.tolist()))
    elif proof['reason'] != 'node cap':
        check(len(planned) == 2)
    check([int(x.sum()) for _, x in planned] == proof['ranks'])
    check(proof['min_boards'] == (None if proof['reason'] == 'node cap' else len(planned)))

    def panel(ids):
        x = np.zeros((48, 48), 'u1')
        x.flat[ids] = 1
        return x
    p, r = shifts[0]
    color = (q.sites % 48 // ((r-p) & -(r-p))) % 2
    three = [(0, panel(q.sites[color == k])) for k in (0, 1) if (color == k).any()]
    three.append((1, panel(q.sites[:1])))
    anchor = proof['anchor']
    pool = np.random.default_rng([w['seed'], 127002]).permutation(q.sites[q.sites != anchor])
    shuffle = []
    for b, x in planned:
        k = int(x.sum())-int(x.flat[anchor])
        shuffle.append((b, panel(np.append(pool[:k], anchor) if x.flat[anchor] else pool[:k])))
        pool = pool[k:]
    schedules = dict(designed=planned, three=three, shuffle=shuffle)
    check(not len(pool) and set(w['probes']) == set(schedules))
    for name, panels in schedules.items():
        occupied = np.zeros((2, 2304), int)
        for (b, x), record in zip(panels, w['probes'][name], strict=True):
            check(record == dict(bit=b, panel=ref.digest(x), grains=int(x.sum())))
            occupied[b] += x.ravel()
            if name != 'shuffle':
                check(all(theorem127.criterion(48, shifts[b], np.flatnonzero(z).tolist()) for z in x))
        check(occupied.max() == 1 and np.array_equal(np.flatnonzero(occupied.any(0)), q.sites))
        check(np.flatnonzero(occupied.all(0)).tolist() == [anchor if name != 'three' else q.sites[0]])
    return schedules


def _reconstruct(q, panels, truth, order, baseline):
    """Find every change from truth that preserves arrivals and departures.

    Each connected unpinned component can flip as a unit. On changing
    alignment, a fixed command-1 reading forces a flip in command 0. Only the
    repeated site's component can be constrained by both commands together.
    """
    panels_seen = np.zeros_like(truth, bool)
    fixed = np.zeros_like(panels_seen)
    groups, replies = [], []
    for b, x in panels:
        y = ref.advance(x, truth[b])
        replies.append(y)
        sites = np.flatnonzero(x)
        fixed[b, sites] = panels_seen[b, sites] = True
        for group in ref.components([x], [y], q.dest[b].T, sites):
            fixed[b, group] = False
            groups.append(group)
    anchor, = np.flatnonzero(panels_seen.all(0)).tolist()
    connected = sorted({anchor}.union(*(g for g in groups if anchor in g)))
    groups = [g for g in groups if anchor not in g]
    if not fixed[:, anchor].any():
        groups.append(connected)
    free = np.zeros_like(truth, bool)
    for g in groups:
        free[:, g] = True
    choices, orders = [], []
    for candidate in q.info['orders']:
        changed = candidate != order
        if changed and fixed[:, anchor].all():
            continue
        # This is one compatible command-0 flip vector. Reverse both
        # commands on each unpinned component if that reduces disagreement.
        first = fixed[1] & changed
        first[connected] = first[anchor]
        delta = np.stack((first, first ^ changed))
        opposite = truth.copy()
        opposite[:, q.sites] = q.dest[:, q.sites].sum(2)-truth[:, q.sites]
        routes = np.where(delta, opposite, truth)
        alt = np.where(delta, truth, opposite)
        cost = (alt != baseline).sum(0)-(routes != baseline).sum(0)
        for g in groups:
            i = min(g)
            sign = int(cost[g].sum()) or int(cost[i])
            if sign < 0 or (sign == 0 and routes[0, i] != q.dest[0, i, 0]):
                routes[:, g] = alt[:, g]
        for (b, x), y in zip(panels, replies, strict=True):
            check(np.array_equal(ref.advance(x, routes[b]), y))
        free |= routes != truth
        orders.append(candidate)
        choices.append(routes)
    best = min(choices, key=lambda m: int((m != baseline).sum()))
    data = dict(remaining=len(groups)+len(orders)-1, orders=orders, anchor=anchor,
                pending=int(free.any(0).sum()), unresolved_links=int(free.sum()),
                replies=ref.digest(*replies))
    return best, free, data


def _task(twin, q, schedules, truth, order, baseline, scenes):
    board, commands, start, word = scenes
    goal = ref.reference._endpoint(start, truth, 16, word)
    check(twin['goal'] == ref.digest(goal) and twin['truth'] == ref.digest(truth.astype('<i4')))
    actual = ref.paths(board, commands, truth)
    check(twin['path_truth'] == ref.digest(actual))
    predictions, counts = {}, Counter()
    for name in ARMS:
        if name == 'frozen':
            routes, free, data = baseline, np.ones_like(truth, bool), {}
        else:
            routes, free, data = _reconstruct(q, schedules[name], truth, order, baseline)
            counts['reconstructed'] += 1
            counts['ambiguous_alignments'] += int(len(data['orders']) == 2)
        s = twin['scores'][name]
        check(s['decode'] == data and s['routes'] == ref.digest(routes.astype('<i4')))
        check(s['pending'] == free.sum() and s['wrong'] == (routes != truth).sum()
              and s['false'] == ((routes != truth) & ~free).sum())
        if s['routes'] not in predictions:
            predictions[s['routes']] = ref.paths(board, commands, routes)
        errors = (predictions[s['routes']] != actual).sum((0, 2, 3)).tolist()
        check(s['errors'] == errors and s['paths'] == errors.count(0))
        counts['paths'] += 2
        for key in ref.POLICIES:
            p = s['plans'][key]
            check(0 <= p['word'] < 2**16)
            end = ref.reference._endpoint(start, truth, 16, p['word'])
            guess = ref.reference._endpoint(start, routes, 16, p['word'])
            check(p['error'] == (end != goal).sum() and p['prediction'] == (guess != end).sum())
            loss = int((guess != goal).sum())
            if key == 'log':
                first = loss
            check((p['chosen'] and loss < first) or (not p['chosen'] and p == s['plans']['log']))
            counts['selected_words'] += 1
    check(twin['path_predictions'] == ref.digest(*predictions.values()))
    return counts


def _world(args):
    from scope_anchor import setting
    w, graph = args
    seed = w['seed']
    src, laws, field = setting(seed, w['group'])
    c = layouts.calibrate(seed, 'blind', graph, src, laws[0], field)
    check(ref.flat._digest(c[3]) == w['calibration'] and sum(a['boards'] for a in c[3]) == w['boards']
          and sum(a['grains'] for a in c[3]) == w['grains'])
    def reject(*args):
        raise ValueError('Unexpected baseline inquiry')
    maps, costs, pending, inquiry, _ = layouts.old._models(graph, c, reject)
    check(not costs['safe'] and inquiry is None and pending['safe'].all())
    q, orders = _geometry(c, field, laws, w)
    schedules = _panels(q, w)
    board = ref.flat.patches._scenes(seed, 127003, 1)[0]
    cmds = np.random.default_rng([seed, 127004]).integers(2, size=32, dtype='u1')
    start = ref.flat.patches._scenes(seed, 127005, 1)[0]
    word = int(np.random.default_rng([seed, 127006]).integers(65536))
    check(word == w['requested'] and ref.digest(start) == w['start'])
    counts = Counter()
    for name, law, order in zip(('same', 'reversed'), laws, orders, strict=True):
        truth = np.stack([ref.flat._addresses(ds)[field.ravel(), ref.flat.SITES] for ds in law])
        for b, v in enumerate(c[0]):
            check(np.array_equal(ref.advance(v.x, truth[b]), v.y))
        counts.update(_task(w['twins'][name], q, schedules, truth, order, maps['safe'],
                            (board, cmds, start, word)))
    original, reverse = [w['twins'][k]['scores']['designed']['decode'] for k in ('same', 'reversed')]
    check(original['orders'] != reverse['orders'] and original['replies'] != reverse['replies'])
    return counts


def _paired(values, saved):
    gain, se = mean(values), stdev(values)/sqrt(len(values))
    check(isclose(gain, saved['gain'], abs_tol=1e-12) and isclose(se, saved['se'], abs_tol=1e-12)
          and (gain > 2*se) == saved['supported'] and (gain < -2*se) == saved['adverse'])


def _totals(result):
    # Recount comparisons from the independently validated individual records.
    for group in (*set(GROUPS), 'all'):
        worlds = [w for w in result['worlds'] if group == 'all' or w['group'] == group]
        totals = result['totals'][group]
        check(totals['worlds'] == 2*len(worlds) == 2*totals['layouts'])
        check(totals['two'] == sum(len(w['probes']['designed']) == 2 for w in worlds))
        check(totals['reasons'] == Counter(w['proof']['reason'] for w in worlds))
        for name in ARMS:
            rows = [t['scores'][name] for w in worlds for t in w['twins'].values()]
            panels = [x for w in worlds for x in w['probes'].get(name, [])]
            s = totals['scores'][name]
            check(s['boards'] == 2*len(panels) and s['grains'] == 2*sum(x['grains'] for x in panels))
            for metric in ('wrong', 'false', 'pending', 'paths'):
                check(s[metric] == sum(r[metric] for r in rows))
            check(s['exact'] == sum(r['wrong'] == 0 for r in rows))
            check(s['certified'] == sum(r['pending'] == 0 for r in rows))
            for policy in ref.POLICIES:
                check(s['goals'][policy] == sum(r['plans'][policy]['error'] == 0 for r in rows))
                check(s['inaccurate'][policy] == sum(r['plans'][policy]['prediction'] > 0 for r in rows))
    all_rows = result['worlds']
    scores = result['totals']['all']['scores']
    designed = scores['designed']
    checks = dict(guarantees=all(w['proof']['min_boards'] is not None for w in all_rows),
                  exact=designed['wrong'] == designed['pending'] == 0,
                  paths=designed['paths'] == 4*len(all_rows),
                  forecasts=sum(designed['inaccurate'].values()) == 0,
                  no_false=sum(s['false'] for s in scores.values()) == 0,
                  reference=scores['three']['wrong'] == 0 and scores['three']['goals'] == designed['goals'],
                  two_board_majority=result['excess_over_half']['supported'],
                  stress=all(w['group'] == 'blind' or w['proof']['reason'] ==
                             ('no partition' if w['group'] == 'obstructed' else 'no room for anchor')
                             for w in all_rows),
                  gains=all(row['supported'] for arm in ('frozen', 'shuffle')
                            for row in result['paired'][arm].values()))
    check(result['decision'] == dict(checks, passed=all(checks.values())))


def audit(record, pilot):
    result = record['result']
    worlds = result['worlds']
    check(result['pilot'] == pilot and record['study'] == 127 and
          ref.flat._digest(result) == record['sha256'] and result['digest'] == ref.flat._digest(worlds))
    seed = 15400127 if pilot else 22700000
    check([(w['seed'], w['group']) for w in worlds] == list(enumerate(GROUPS*(1 if pilot else 8), seed)))
    graph = layouts.old.design.frozen()
    totals = Counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(_world, [(w, graph) for w in worlds]):
            totals.update(row)
    main = [w for w in worlds if w['group'] == 'blind']
    _paired([float(len(w['probes']['designed']) == 2)-.5 for w in main], result['excess_over_half'])
    for arm in ARMS[:-1]:
        for metric in ('paths', 'goals'):
            def value(s):
                return s['paths']/2 if metric == 'paths' else float(s['plans']['log']['error'] == 0)
            differences = [mean(value(t['scores']['designed'])-value(t['scores'][arm])
                                for t in w['twins'].values()) for w in main]
            _paired(differences, result['paired'][arm][metric])
    _totals(result)
    return dict(source=record['sha256'], pilot=pilot, layouts=len(worlds), worlds=len(worlds)*2,
                checked=totals, paired_checks=7, two=sum(len(w['probes']['designed']) == 2 for w in worlds),
                reasons=Counter(w['proof']['reason'] for w in worlds))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--folder', type=Path, default=FOLDER)
    args = parser.parse_args()
    src = args.folder/('pilot.json' if args.pilot else 'summary.json')
    print(json.dumps(audit(json.loads(src.read_bytes()), args.pilot), sort_keys=True, separators=(',', ':')))
