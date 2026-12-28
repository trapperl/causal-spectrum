"""Study 161. Map construction, blinded routing and equal-size count tables.

Only the driver controls stage order. Every source read here uses the saved
single-fold path. The map builder has no access to either evaluation fold.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from random import Random
from time import perf_counter_ns as clock

import distill158_data as data
import distill158_deploy as base
from distill158_deploy import require
from distill158_run import save
import distill159_deploy as deploy
import distill159_inputs as inputs
import distill159_roles as roles
import context160_maps as maps
import context160_operator as operator

ARMS = ('C', 'D', 'H', 'N0')
SIZES = (2573, 2573, 2572, 2572)
COUNT = SIZES[2]
TEST = (2, 3)
TABLES = ('fresh', 'reuse0', 'reuse1')


def seal(path, obj):
    save(path, obj)
    return path, sha256(path.read_bytes()).digest()


def read(sealed):
    path, digest = sealed
    raw = path.read_bytes()
    require(sha256(raw).digest() == digest, 'changed sealed record')
    return json.loads(raw)


def check_membership(manifest):
    require(tuple(map(len, manifest.folds)) == SIZES, 'wrong fold sizes')
    ids = [i for group in (*manifest.folds, manifest.confirmation) for i in group]
    require(len(set(ids)) == len(ids) == len(set(manifest.component[i] for i in ids))
            and all(manifest.component[i] == i for i in ids), 'overlapping source components')


def _masked(raw):
    clean = data.masked(raw)
    u = data.addresses(clean)
    require(u == data.addresses(raw) == data.addresses(data.masked(raw, invert=True)),
            'covered tiles changed an input')
    return clean, u


def _construct(x, y, ids, banks):
    start = clock()
    raw = maps._counts(x, y)
    support = [sum(raw.get(u, ())) for u in range(256)]
    # 0,1,2 are INTERNAL tags. The sentinel 3 is absent from this fit.
    profiles, op = operator.profiles(x, y, ids, banks, 3, shuffles=False)
    require(set(profiles) == {'C', 'H', 'N0'} and not op['n_seeds']
            and op['own_weight_checks'] == op['bank_query_patterns']
            and op['query_contexts'] == 70*len(x), 'operator checks')
    profiles['D'] = {u: roles._pooled(row) for u, row in raw.items()}
    profile_ns = clock()-start
    t = clock()
    routing, audits = {}, {}
    for key in ARMS:
        groups, audits[key] = maps.construct(profiles[key], support)
        require(tuple(sorted(groups)) == groups and all(tuple(sorted(g)) == g for g in groups),
                'noncanonical groups')
        # Canonical group numbers. Reserve k for all unsupported patterns.
        route = [len(groups)]*256
        for i, group in enumerate(groups):
            for u in group:
                require(route[u] == len(groups), 'repeated pattern')
                route[u] = i
        require(all((route[u] < len(groups)) == bool(support[u]) for u in range(256)),
                'incomplete partition')
        routing[key] = route
    diff = {}
    for a, b in combinations(ARMS, 2):
        p, q = routing[a], routing[b]
        diff[a+'_'+b] = sum((p[i] == p[j]) != (q[i] == q[j])
                            for i, j in combinations(range(256), 2))
        require((diff[a+'_'+b] == 0) == (p == q), 'partition identity')
    times = dict(profiles=profile_ns, grouping=clock()-t)
    audit = dict(operator=op, profiles=audits, changed_pairs=diff,
                 budget_ok={k: audits[k]['groups'] == 16 for k in ARMS},
                 support_min=min(map(sum, raw.values())), support_max=max(support),
                 supported=len(raw))
    return routing, audit, times


def build(stream, manifest, out):
    """Expose only folds 0 and 1. Keep their two reuse panels separate."""
    start = clock()
    check_membership(manifest)
    original, x, y = {}, {}, {}
    reuse = {}
    for f in (0, 1):
        original[f] = manifest.folds[f]
        raw = inputs._scoring_read(stream, manifest, f)
        _, x[f] = _masked(raw)
        y[f] = data.targets(raw)
        require(len(x[f]) == len(y[f]) == 2*SIZES[f], 'map input coverage')
        reuse[f] = (x[f][:2*COUNT], y[f][:2*COUNT])
    # Alternate originals by fold, never by side. Only the readout panels
    # truncate. Both final originals still participate in learning the maps.
    ids, addresses, outcomes, banks = [], [], [], []
    for j, pair in enumerate(zip(original[0], original[1], strict=True)):
        for f, i in enumerate(pair):
            ids.extend((2*i, 2*i+1))
            addresses.extend(x[f][2*j:2*j+2])
            outcomes.extend(y[f][2*j:2*j+2])
            banks.extend([(2*j+f) % 3]*2)
    counts = Counter(banks[::2])
    require(counts == {0: 1716, 1: 1715, 2: 1715}
            and len(set(ids)) == len(ids) == 10292 and banks[::2] == banks[1::2],
            'internal split')
    preparation = clock()-start
    routing, audit, times = _construct(addresses, outcomes, ids, banks)
    audit['banks'] = [counts[j] for j in range(3)]
    times['preparation'] = preparation
    frozen = seal(out/'maps.private.json', routing)
    require(read(frozen) == routing, 'map seal')
    return frozen, reuse, audit, times


def blind(stream, manifest, out, maps_seal, sizes):
    """No outcome extraction. Seal both routing panels and fair bits."""
    routing = read(maps_seal)
    routes = {k: [] for k in ARMS}
    masked, codes, picks = {}, {}, []
    for f in TEST:
        raw = inputs._scoring_read(stream, manifest, f)
        masked[f], codes[f] = _masked(raw)
        require(len(codes[f]) == 2*COUNT, 'blinded panel coverage')
        for k in ARMS:
            # For information scoring, 16 always denotes fallback, even on
            # a short map. The deployment writer uses its local last row k.
            routes[k].extend(16 if routing[k][u] == sizes[k] else routing[k][u]
                             for u in codes[f])
        rng = Random(16110+f)
        picks.extend(rng.getrandbits(1) for _ in range(COUNT))
    return masked, codes, seal(out/'routes.private.json', dict(routes=routes, picks=picks))


def _fill(route, k, x, y):
    """All regular rows start at one, including groups absent here."""
    require(len(route) == 256 and 0 < k <= 16 and len(x) == len(y) > 0, 'readout shape')
    rows = [[1]*16 for _ in range(k+1)]
    for u, label in zip(x, y, strict=True):
        r = route[u]
        require(0 <= r <= k and 0 <= label < 16, 'bad count code')
        if r < k:
            rows[r][label] += 1
        rows[k][label] += 1
    unsupported = sum(route[u] == k for u in x)
    require(sum(rows[k])-16 == len(y) and
            sum(sum(row)-16 for row in rows[:k]) == len(y)-unsupported, 'lost counts')
    return tuple(map(tuple, rows)), dict(empty_groups=sum(sum(r) == 16 for r in rows[:k]),
                                        fallback_count_windows=unsupported)


def _predict(out, name, score_fold, source_fold, counts, routing, sizes, masked, codes):
    """This builder receives one count panel and only masked scoring inputs."""
    expected = {'fresh': 5-score_fold, 'reuse0': 0, 'reuse1': 1}
    require(score_fold in TEST and expected[name] == source_fold != score_fold
            and len(counts[0]) == len(codes) == 2*COUNT, 'incorrect count panel')
    where = out / f'fold{score_fold}-{name}'
    where.mkdir()
    alt = data.masked(masked, invert=True)
    answers, audit = {}, {}
    for key in ARMS:
        route, k = routing[key], sizes[key]
        rows, stats = _fill(route, k, *counts)
        directory = where / key
        directory.mkdir()
        stats['storage'] = deploy.store(directory, 'mean', (route, rows))
        require(stats['storage']['payload'] == 1344, 'unequal deployment payload')
        predict = base.restore(directory/'mean')
        answers[key] = predict(masked)
        require(answers[key] == [rows[route[u]] for u in codes] == predict(alt),
                'changed readout after masking or round trip')
        stats['fallback_score_windows'] = sum(route[u] == k for u in codes)
        audit[key] = stats
    return answers, audit


def freeze(stream, manifest, out):
    """Seal the entire experiment before either scorer receives labels."""
    start = clock()
    maps_seal, reuse, audit, times = build(stream, manifest, out)
    t = clock()
    sizes = {k: a['groups'] for k, a in audit['profiles'].items()}
    masked, codes, route_seal = blind(stream, manifest, out, maps_seal, sizes)
    times['routing'] = clock()-t
    read(route_seal)
    routing = read(maps_seal)
    predictions = {name: {k: [] for k in ARMS} for name in TABLES}
    tables = {}
    t = clock()
    for f in TEST:
        donor = 5-f
        fresh = codes[donor], inputs.truth(stream, manifest, donor)
        for name, src, panel in [('fresh', donor, fresh), ('reuse0', 0, reuse[0]),
                                 ('reuse1', 1, reuse[1])]:
            values, stats = _predict(out, name, f, src, panel, routing, sizes, masked[f], codes[f])
            tables[f'{f}_{name}'] = dict(source=src, arms=stats)
            for k in ARMS:
                predictions[name][k].extend(values[k])
        del fresh
    require(len({p.read_bytes() for p in out.glob('fold*/*/mean/format.json')}) == 1,
            'unequal table metadata')
    times['count_and_predict'] = clock()-t
    t = clock()
    forecast_seal = seal(out/'forecasts.private.json', predictions)
    del predictions
    routing = read(maps_seal)
    identical = {(a, b) for a in ARMS for b in ARMS if a != b and routing[a] == routing[b]}
    blind_record = read(route_seal)
    forecasts = read(forecast_seal)
    for k in ARMS:
        require(blind_record['routes'][k].count(16) == sum(
            tables[f'{f}_fresh']['arms'][k]['fallback_score_windows'] for f in TEST),
            'fallback routing mismatch')
    for name in TABLES:
        for a, b in identical:
            require(forecasts[name][a] == forecasts[name][b], 'identical maps changed answers')
    audit.update(count_originals=COUNT, tables=tables,
                 identical=[list(pair) for pair in sorted(identical)], sealed=True)
    times['sealing'] = clock()-t
    times['freeze_total'] = clock()-start
    return blind_record, forecasts, identical, audit, times
