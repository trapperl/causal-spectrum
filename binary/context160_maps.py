"""160. Only the construction profiles vary. Every readout uses real counts.

The integer distance filter orders disjoint intervals. Every overlap, including
ties, is resolved by the exact 158 rational cost before clustering.
"""

from collections import Counter
from heapq import heapify, heappush, heappop
from itertools import combinations
from math import lcm
from random import Random
from time import perf_counter_ns as clock

import distill158_roles as old
import distill159_roles as pooled
from distill158_deploy import require
import context160_operator as context

MATCHED = ('D', 'R', 'B8', 'C', 'H', 'N0', 'T8', 'T', 'A8', 'A') + tuple(
    f'{k}_{i}' for k in 'NZY' for i in range(4))
ARMS = MATCHED + ('U',)


def _counts(addresses, actual):
    require(len(addresses) == len(actual) > 0, 'misaligned counts')
    hist = {}
    for u, y in zip(addresses, actual):
        require(type(u) is int and 0 <= u < 256 and type(y) is int and 0 <= y < 16,
                'invalid code')
        if u not in hist:
            hist[u] = [0]*16
        hist[u][y] += 1
    return {u: tuple(r) for u, r in hist.items()}


def direct(addresses, actual, folds):
    """B8 counts each query once, even when its bank has little support."""
    raw = _counts(addresses, actual)
    by_fold = {f: Counter(u for u, g in zip(addresses, folds, strict=True) if g == f)
               for f in sorted(set(folds))}
    require(len(by_fold) == 3, 'fitting folds')
    terms = {u: [] for u in raw}
    empty = 0
    for f, queries in by_fold.items():
        x, y = zip(*((u, a) for u, a, g in zip(addresses, actual, folds) if g != f))
        bank = _counts(x, y)
        prior = old._sum(bank.values())
        for u, n in queries.items():
            if u not in bank:
                empty += n
            terms[u].append((bank.get(u, prior), n))
    b8 = {}
    for u, votes in terms.items():
        den = lcm(*(sum(r) for r, n in votes))
        row = old._sum(tuple(x * n * (den // sum(r)) for x in r) for r, n in votes)
        require(sum(row) == den * sum(raw[u]), 'B8 normalization')
        b8[u] = row
    return dict(R=raw, D={u: pooled._pooled(r) for u, r in raw.items()}, B8=b8), empty


def _edges(initial, rows):
    """Assign exact integer ranks to complete-link base edges.

    For one component, x = floor(S p) - floor(S q) differs from
    S(p-q) by less than one. The squares differ by <= 2S+1, so a sum
    over 24 components differs by <= 24(2S+1). The common factor 6
    has no bearing on order. Split only at gaps larger than twice
    that bound. Resolve entire connected overlap blocks by Fractions.
    """
    scale = 1 << 64
    gap = 48 * (2 * scale + 1)
    exact = {g: old._profile(rows[g[0]]) for g in initial}
    grid = {g: tuple((x * scale) // den for x in m) for g, (m, den) in exact.items()}
    rough = sorted((sum((x-y)**2 for x, y in zip(grid[a], grid[b])), a, b)
                   for a, b in combinations(initial, 2))
    ranks = {}
    i = refined = 0
    while i < len(rough):
        end = i + 1
        while end < len(rough) and rough[end][0] - rough[end-1][0] <= gap:
            end += 1
        if end == i + 1:
            _, a, b = rough[i]
            ranks[a, b] = i
        else:
            refined += end - i
            values = sorted((old._edge('mean', exact[a], exact[b], 1, 1)[0], a, b)
                            for _, a, b in rough[i:end])
            prev = None
            for j, (cost, a, b) in enumerate(values, start=i):
                if cost != prev:
                    rank, prev = j, cost
                ranks[a, b] = rank
        i = end
    return ranks, refined


def _merge(initial, rows, orders=None):
    cache, refined = _edges(initial, rows)
    if orders is not None:
        # These ranks and the lexicographic member keys determine the
        # entire merge sequence, including every tie after each update.
        orders.append(cache.copy())
    heap = [(rank, a, b) for (a, b), rank in cache.items()]
    heapify(heap)
    active = set(initial)

    def drop(a, b):
        return cache.pop((a, b) if a < b else (b, a))

    while len(active) > 16:
        _, a, b = heappop(heap)
        if a not in active or b not in active:
            continue
        drop(a, b)
        active.remove(a)
        active.remove(b)
        group = tuple(sorted(a + b))
        for other in active:
            rank = max(drop(a, other), drop(b, other))
            left, right = sorted((group, other))
            cache[left, right] = rank
            heappush(heap, (rank, left, right))
        active.add(group)
    return tuple(sorted(active)), refined


def construct(rows, support, orders=None):
    start = clock()
    require(set(rows) == {u for u, n in enumerate(support) if n} and all(
        len(r) == 16 and all(type(x) is int and x >= 0 for x in r) and sum(r) > 0
        for r in rows.values()), 'profile support or mass')
    initial, audit = old._exact(rows, support)
    groups, refined = _merge(initial, rows, orders)
    require(len(groups) == min(16, len(initial)), 'group count')
    audit.update(groups=len(groups), sizes=sorted(map(len, groups)),
                 fit_weights=sorted(sum(support[u] for u in g) for g in groups),
                 refined_edges=refined, profile_bits=max(sum(r).bit_length() for r in rows.values()),
                 grouping_ns=clock()-start)
    return groups, audit


def independent_c(addresses, actual, ids, folds, fold):
    """No teacher, outer bits, donor order, shared profile or grouping cache."""
    start = clock()
    hist = _counts(addresses, actual)
    profiles, _ = context.profiles(addresses, actual, ids, folds, fold, only_c=True)
    profile_ns = clock()-start
    require(set(profiles) == {'C'}, 'C-only reconstruction')
    groups, audit = construct(profiles['C'], [sum(hist.get(u, ())) for u in range(256)])
    model = pooled._deploy(groups, hist, addresses, actual)
    return model, dict(profile_ns=profile_ns, grouping_ns=audit['grouping_ns'],
                       total_training_ns=clock()-start)


def fit(profiles, addresses, actual, independent):
    """No profile can write a count into the deployed model."""
    counts = _counts(addresses, actual)
    require(profiles['R'] == counts and set(profiles) == set(MATCHED) | {'Traw'},
            'profile inventory')
    support = [sum(counts.get(u, ())) for u in range(256)]
    groups, audits, orders = {}, {}, []
    for key in (*MATCHED, 'Traw'):
        check = orders if key in ('T', 'Traw') else None
        groups[key], audits[key] = construct(profiles[key], support, check)
    for u in counts:
        t, r = profiles['T'][u], profiles['Traw'][u]
        require(all(47*x*sum(r) == (sum(r) + 31*y)*sum(t) for x, y in zip(t, r)),
                'teacher affine transform')
    require(orders[0] == orders[1] and groups['T'] == groups.pop('Traw') and
            all(audits['T'][k] == audits['Traw'][k] for k in
                ('exact_roles', 'joint_equal_pairs', 'marginal_only_pairs')),
            'constant teacher smoothing changed sharing or merges')
    groups['U'] = tuple((u,) for u in sorted(counts))
    models = {k: pooled._deploy(g, counts, addresses, actual) for k, g in groups.items()}
    require(independent == models['C'], 'independent C map or real counts differ')
    same = []
    for i, j in combinations(ARMS, 2):
        if groups[i] == groups[j]:
            require(models[i] == models[j], 'identical partitions changed answers')
            same.append([i, j])
    changes = {base: {k: pooled._changed(models[base], models[k], sorted(counts))
                      for k in ARMS} for base in ('C', 'T')}
    return models, dict(supported=len(counts), min_support=min(map(sum, counts.values())),
                        max_support=max(support), profiles=audits, identical_maps=same,
                        changed_co_memberships=changes, teacher_affine_verified=True,
                        budget_ok={k: len(groups[k]) == 16 for k in MATCHED})


def checks():
    # A planted four-way parity with no lower-order signal. One context
    # fixes the answer and the other 69 each split their vote equally.
    x = list(range(256))*3
    y = [(u & 15).bit_count() % 2 for u in x]
    p, _ = context.profiles(x, y, list(range(768)), [i//256 for i in range(768)], 3,
                            only_c=True)
    require(all(r[y[u]]*140 == sum(r)*71 and r[1-y[u]]*140 == sum(r)*69
                for u, r in p['C'].items()), 'planted separating context')
    groups, audit = construct(p['C'], [3]*256)
    require(audit['groups'] == 2 and all(len({y[u] for u in g}) == 1 for g in groups),
            'exact sharing or insufficient group handling')
    # 01 has no bank support for the fold where it occurs. Pattern 00
    # contributes twice from fold 0 and once from fold 1.
    p, empty = direct([0, 0, 0, 1, 2], [0, 0, 1, 0, 1], [0, 0, 1, 1, 2])
    require(empty == 2 and old._normal(p['B8'][0])[:2] == (1, 2)
            and old._normal(p['B8'][1])[:2] == (2, 1), 'B8 prior or query weighting')
    # The last family forces near-ties below the grid precision. Cross-check
    # both ranking and final groups against the original exact implementation.
    rng = Random(16005)
    for rows in (
        {u: (1,)*16 for u in range(32)},
        {u: tuple(int(k == u % 16) for k in range(16)) for u in range(32)},
        {u: tuple(rng.randrange(5) for _ in range(16)) for u in range(48)},
        {u: tuple((1 << 270) + rng.randrange(7) for _ in range(16)) for u in range(24)},
    ):
        support = [int(u in rows) for u in range(256)]
        initial, _ = old._exact(rows, support)
        ranks, _ = _edges(initial, rows)
        exact = {pair: old._edge('mean', *(old._profile(rows[g[0]]) for g in pair), 1, 1)[0]
                 for pair in ranks}
        order = sorted(set(exact.values()))
        rank_order = sorted(set(ranks.values()))
        require(len(order) == len(rank_order) and
                all(order[rank_order.index(rank)] == exact[pair] for pair, rank in ranks.items()),
                'incorrect exact edge ranks')
        require(construct(rows, support)[0] == old._cluster(initial, rows, support, 'mean'),
                'Mean-link reference mismatch')
