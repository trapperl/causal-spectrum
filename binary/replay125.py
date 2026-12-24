"""Post-score audit of the 125 interventions, maps and selected words.

Reuse generators, 115 support masks and 119's frozen fallback. Use the answer
key here to count alternative maps by connected flips. Do not invoke the new
proposal, parity decoder, forecast routine, planner or study scorer.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np

import layout125 as layouts
import replay120 as reference


flat, old = reference.flat, layouts.old
ARMS = ('frozen', 'fixed', 'shuffle', 'designed')
POLICIES = ('log', 'learned', 'outcome', 'two')
SOURCE = '70c61d0d0ecdf10ed8360e73ce1c6b17bbc1272369506b48fd4e58f6851a1320'


def check(ok):
    if not ok:
        raise ValueError('125 replay discrepancy')


def digest(*arrays):
    return sha256(b''.join(x.tobytes() for x in arrays)).hexdigest()


def advance(x, route):
    return flat._step(x.reshape(-1, 2304), route)[0].reshape(x.shape)


def paths(board, commands, routes):
    history = np.empty((33, 2, 48, 48), 'u1')
    history[0] = board
    for t, b in enumerate(commands):
        for j in range(2):
            history[t+1, j] = advance(history[t, j], routes[b ^ j])
    return history


def components(boards, answers, dest, sites):
    """All solutions differ from the true choices by flipping whole components.

    An empty cell has at most two candidate senders, so an unchanged arrival
    requires zero or two flips there. Each departure gives a unary restriction.
    """
    neighbors = defaultdict(set)
    fixed = set()
    for x, y in zip(boards, answers, strict=True):
        incoming = defaultdict(list)
        for i in np.flatnonzero(x).tolist():
            for t in dest[:, i]:
                if x.flat[t] == 0:
                    incoming[t].append(i)
                if (x.flat[t] == 0 and y.flat[t] == 1) != (y.flat[i] == 0):
                    fixed.add(i)
        for senders in incoming.values():
            if len(senders) == 1:
                fixed.update(senders)
            else:
                i, j = senders
                neighbors[i].add(j)
                neighbors[j].add(i)
    seen = set()
    for site in sites.tolist():
        if site in seen:
            continue
        group = [site]
        seen.add(site)
        for i in group:
            for j in neighbors[i]-seen:
                group.append(j)
                seen.add(j)
        if fixed.isdisjoint(group):
            yield group


def purchases(w, c, masks, law, truth, baseline):
    q = w['proposal']
    b, anchor = q['bit'], q['anchor']
    views, shifts, pins = c[:3]
    order = [shifts[1].index(law[1][law[0].index(k)]) for k in shifts[0]]
    check(order in q['orders'] and len(q['orders']) == 2 and b == 0)
    a, d = masks
    free = (a.sum(0) > 1) & (d.sum(0) > 1)
    proof = q['certificate']
    check(free.sum() == proof['free'] == proof['min_grains']-1 == proof['log2_maps']-1)
    check(not free[anchor] and proof['min_boards'] == 2)
    tables = [flat._addresses(k) for k in shifts]
    other = truth.copy()
    for j, mask in enumerate(masks):
        pair = np.flatnonzero(mask[:, np.flatnonzero(free)[0]])
        check(len(pair) == 2 and mask[:, free].sum() == 2*free.sum() and mask[pair][:, free].all())
        dest = tables[j][pair][:, free]
        panel = views[j].x.reshape(4, -1)
        check(panel[panel[:, free].argmax(0), dest].all())
        check(free[dest].all(0).sum() == proof['internal_triples'][j] > 0)
        other[j, free] = dest.sum(0)-truth[j, free]
    anchors = []
    for p in q['orders']:
        support = a & d[p]
        check(np.array_equal(support.sum(0), 1+free))
        labels = support.argmax(0)
        anchors.append(labels[anchor])
        for j, ids in enumerate((labels, np.array(p)[labels])):
            v = views[j]
            check(np.array_equal(advance(v.x, tables[j][ids, flat.SITES]), v.y))
            if pins[j]:
                i, move = pins[j]
                check(shifts[j][ids[i]] == move and not free[i])
    check(sorted(anchors) == q['pair'])
    sites = np.sort(np.append(np.flatnonzero(free), anchor))
    dest = tables[b][q['pair']]
    stripe = q['stripe']
    parity = divmod(sites, 48)[stripe['axis']]//stripe['width'] % 2
    designed = np.concatenate([sites[parity == k] for k in (0, 1)])
    shuffle = np.random.default_rng([w['seed'], 125006]).permutation(designed)
    for name, ids in zip(ARMS[1:], (sites, shuffle, designed), strict=True):
        groups = np.split(ids, [int((parity == 0).sum())])
        boards = np.zeros((2, 48, 48), 'u1')
        for x, g in zip(boards, groups, strict=True):
            x.flat[g] = 1
            if name == 'designed':
                check(np.unique(dest[:, g]).size == 2*len(g) and not x.ravel()[dest[:, g]].all(0).any())
        answers = advance(boards, truth[b])
        score = w['scores'][name]
        info = score['decode']
        check(info['evidence'] == digest(boards, answers) and score['extra'] == list(map(len, groups)))
        parts = list(components(boards, answers, dest, sites))
        # On the scored schedules the witness is always forced. Thus only the
        # true alignment survives and all unforced groups flip both commands.
        check(all(anchor not in part for part in parts) and info['orders'] == [order])
        check(len(parts) == info['remaining'] and info['pending'] == sum(map(len, parts)))
        check(name != 'designed' or not parts)
        routes = truth.copy()
        cost = (other != baseline).sum(0)-(truth != baseline).sum(0)
        for part in parts:
            # Tied components follow their smallest site's preferred choice,
            # falling back to the first displacement on a second tie.
            i = min(part)
            change = int(cost[part].sum()) or int(cost[i])
            if change < 0 or (change == 0 and truth[b, i] != dest[0, i]):
                routes[:, part] = other[:, part]
        check(np.array_equal(advance(boards, routes[b]), answers))
        check(info['unresolved_links'] == 2*info['pending'])
        yield name, (routes, info['unresolved_links'])


def world(w, graph):
    seed, group = w['seed'], w['group']
    src, law, field = layouts.setting(seed, group)
    truth = np.stack([flat._addresses(k)[field.ravel(), flat.SITES] for k in law])
    check(digest(truth.astype('<i4')) == w['truth'])
    c = layouts.calibrate(seed, group, graph, src, law, field)
    masks, count = old.alt.solver.solve(*c[:3])
    check(count == w['proposal']['count'])
    maps, costs, pending, inquiry, status = old._models(graph, c, lambda j, x: advance(x, truth[j]))
    check(not costs['safe'] and status == w['frozen_status'] and flat._digest([c[3], inquiry]) == w['seen'])
    check(w['boards'] == sum(a['boards'] for a in c[3]) and w['grains'] == sum(a['grains'] for a in c[3]))
    baseline = maps['safe']
    variants = dict.fromkeys(ARMS, (baseline, 2*int(pending['safe'].sum())))
    check(not w['scores']['frozen']['extra'] and variants['frozen'][1] == (0 if group == 'unique' else 4608))
    if group in ('paired', 'changed'):
        check(count == 2 and w['proposal']['status'] == 'certified')
        check(src[0] == law[0] and src[1] == (law[1] if group == 'paired' else law[1][::-1]))
        variants.update(purchases(w, c, masks, law, truth, baseline))
    else:
        unique = group == 'unique'
        check(w['proposal']['status'] == ('unique' if unique else 'unsupported'))
        check(count == (1 if unique else 2) and unique == bool(np.array_equal(truth, baseline)))
        check(all(w['scores'][name] == w['scores']['frozen'] for name in ARMS))
    board = flat.patches._scenes(seed, 125002, 1)[0]
    commands = np.random.default_rng([seed, 125003]).integers(2, size=32, dtype='u1')
    actual = paths(board, commands, truth)
    check(digest(actual) == w['path_truth'])
    start = flat.patches._scenes(seed, 125004, 1)[0]
    word = int(np.random.default_rng([seed, 125005]).integers(65536))
    goal = reference._endpoint(start, truth, 16, word)
    check(w['requested'] == word and w['start'] == digest(start) and w['goal'] == digest(goal))
    pred = {}
    for name, (routes, unknown) in variants.items():
        s = w['scores'][name]
        check(digest(routes.astype('<i4')) == s['routes'] and s['wrong'] == (routes != truth).sum())
        check(s['pending'] == unknown and s['false'] == 0)
        if not unknown:
            check(not s['wrong'])
        forecast = paths(board, commands, routes)
        pred[s['routes']] = forecast
        check((forecast != actual).sum((0, 2, 3)).tolist() == s['errors'] and s['paths'] == s['errors'].count(0))
        for policy in POLICIES:
            p = s['plans'][policy]
            check(0 <= p['word'] < 65536)
            end = reference._endpoint(start, truth, 16, p['word'])
            guess = reference._endpoint(start, routes, 16, p['word'])
            check(p['error'] == (end != goal).sum() and p['prediction'] == (guess != end).sum())
            loss = (guess != goal).sum()
            if policy == 'log':
                first = loss
            check((p['chosen'] and loss < first) or (not p['chosen'] and p == s['plans']['log']))
    check(digest(*pred.values()) == w['path_predictions'])


def audit():
    j = json.loads((Path(__file__).resolve().parents[1]/'results/125-witness/summary.json').read_bytes())
    r = j['result']
    rows = r['worlds']
    check(j['sha256'] == flat._digest(r) == SOURCE and r['digest'] == flat._digest(rows))
    graph = old.design.frozen()
    for i, (w, group) in enumerate(zip(rows, ('paired', 'changed', 'unique', 'blind', 'mixed')*12, strict=True)):
        check(w['seed'] == 22500000+i and w['group'] == group)
        world(w, graph)
    main = [w for w in rows if w['group'] in ('paired', 'changed')]
    for name in ARMS[:-1]:
        for metric in ('paths', 'goals'):
            def value(s):
                return s['paths']/2 if metric == 'paths' else int(s['plans']['log']['error'] == 0)
            diff = [value(w['scores']['designed'])-value(w['scores'][name]) for w in main]
            result = r['paired'][name][metric]
            gain, se = mean(diff), stdev(diff)/sqrt(len(diff))
            check(isclose(gain, result['gain']) and isclose(se, result['se']) and gain > 2*se and result['supported'])
    check(all(r['decision'].values()))
    return dict(source=SOURCE, worlds=len(rows), alignments=len(main), matched_maps=3*len(main),
                paths=len(rows)*len(ARMS)*2, selected_words=len(rows)*len(ARMS)*len(POLICIES),
                primary_log_goals={name: sum(w['scores'][name]['plans']['log']['error'] == 0
                                            for w in main) for name in ARMS},
                control_status=Counter(w['proposal']['status'] for w in rows if w not in main),
                paired_checks=6)


if __name__ == '__main__':
    print(json.dumps(audit(), sort_keys=True, separators=(',', ':')))
