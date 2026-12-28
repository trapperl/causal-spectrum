"""Study 159. Learn maps on fit rows, then give every map the same count head.

No scoring records or persistent fit state. A model is (route, joint_rows).
The last row is the global fallback. Remove diagnostics['_private'] before
reporting. Counts and rational comparisons use arbitrary precision integers.
"""
from collections import Counter
from fractions import Fraction
from heapq import heappop, heappush
from itertools import combinations
from random import Random

if __package__:
    from . import distill158_roles as base
else:
    import distill158_roles as base


CONTEST = ("protect", "mean", "ward", "direct_protect", "direct_mean",
           "direct_ward", "greedy", "shuffle")
ARMS = CONTEST + ("U", "prior")


def _sum2(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _pooled(row):
    return tuple(v + 1 for v in row)


def _loss(raw):
    """Unrounded sum over training windows and six questions, not their mean."""
    n = sum(raw)
    d = n + 16
    # A pair outcome comprises four joint cells, each given one extra count.
    correction = sum((n * (m + 4) - 2 * d * m) * (m + 4)
                     for m in base._marginal(raw))
    return Fraction(6 * n * d * d + correction, d * d)


def _greedy(counts):
    """Start with singletons. Keep unchanged edges and discard stale heap entries."""
    rows = {(u,): r for u, r in sorted(counts.items())}
    losses = {g: _loss(r) for g, r in rows.items()}
    heap = []

    def add(a, b):
        if a > b:
            a, b = b, a
        delta = _loss(_sum2(rows[a], rows[b])) - losses[a] - losses[b]
        heappush(heap, (delta, a, b))  # keep negative increases and exact ties

    for a, b in combinations(rows, 2):
        add(a, b)
    while len(rows) > base.K:
        delta, a, b = heappop(heap)
        if a not in rows or b not in rows:
            continue
        group = tuple(sorted(a + b))
        rows[group] = _sum2(rows.pop(a), rows.pop(b))
        losses[group] = _loss(rows[group])
        base._require(losses[group] == delta + losses.pop(a) + losses.pop(b),
                      "inconsistent training loss")
        for other in rows:
            if other != group:
                add(other, group)
    return tuple(sorted(rows))


def _evidence(addresses, soft, actual):
    base._require(len(addresses) == len(soft) == len(actual) > 0, "unaligned fit")
    support, teacher, counts = [0] * 256, {}, {}
    for u, row, y in zip(addresses, soft, actual):
        base._require(type(u) is int and 0 <= u < 256 and
                      type(y) is int and 0 <= y < 16, "invalid fit code")
        base._require(len(row) == 16 and sum(row) == 47 and
                      all(type(x) is int and x >= 1 for x in row), "teacher counts")
        if not support[u]:
            teacher[u], counts[u] = [0]*16, [0]*16
        support[u] += 1
        counts[u][y] += 1
        for j, x in enumerate(row):
            teacher[u][j] += x
    return support, teacher, counts


def _maps(addresses, soft, support, teacher, counts):
    # D exact sharing uses the add-one spellings, as in 158. Those pseudocounts
    # are discarded after the map is learned. Weights remain true window counts.
    direct = {u: _pooled(r) for u, r in counts.items()}
    maps, certificates, sharing, traces = {}, {}, {}, {}
    for source, prefix, rows in (("teacher", "", teacher), ("direct", "direct_", direct)):
        initial, sharing[source] = base._exact(rows, support)
        traces[source] = []
        for kind in ("protect", "mean", "ward"):
            arm = prefix + kind
            witness = traces[source] if kind == "protect" else None
            groups = base._cluster(initial, rows, support, kind, witness)
            if witness is not None:
                base._require(len(witness) == len(initial) - len(groups),
                              "missing Protect witnesses")
            maps[arm] = groups
            # These certificates apply only to the construction profiles.
            if source == "teacher":
                centroid = base._model(groups, lambda g: base._sum(rows[u] for u in g))
            else:
                centroid = base._model(groups, lambda g: base._weighted(g, rows, support))
            audit = base._certificate(groups, centroid, rows)
            if source == "teacher":
                audit["swap_questions_checked"] = base._identity(addresses, soft, centroid)
            certificates[arm] = audit

    maps["greedy"] = _greedy(counts)
    inputs = sorted(counts)
    protected = maps["protect"]
    assignment = {u: i for i, g in enumerate(protected) for u in g}
    ids = [assignment[u] for u in inputs]
    Random(15803).shuffle(ids)
    shuffled = tuple(tuple(u for u, j in zip(inputs, ids) if j == i)
                     for i in range(len(protected)))
    base._require(list(map(len, shuffled)) == list(map(len, protected)), "shuffle sizes")
    maps["shuffle"] = shuffled
    maps["U"] = tuple((u,) for u in inputs)
    maps["prior"] = (tuple(inputs),)
    return maps, sharing, certificates, traces


def _deploy(groups, counts, addresses, actual):
    """Build from address histograms. Audit independently from routed windows."""
    inputs = sorted(counts)
    base._require(sorted(u for g in groups for u in g) == inputs and all(groups),
                  "nonpartition or empty group")
    route, rows = base._model(groups, lambda g: _pooled(base._sum(counts[u] for u in g)))
    last = len(groups)
    base._require(all((route[u] == last) == (u not in counts) for u in range(256)),
                  "invalid fallback route")
    rebuilt = [[1]*16 for _ in rows]
    for u, y in zip(addresses, actual):
        rebuilt[route[u]][y] += 1
        rebuilt[last][y] += 1
    base._require(rows == tuple(map(tuple, rebuilt)), "routed count reconstruction")
    for y in range(16):
        base._require(sum(r[y]-1 for r in rows[:-1]) == sum(counts[u][y] for u in inputs),
                      "lost or repeated outcome")
    base._require(all(0 < min(r) and max(r) < 1 << 32 for r in rows),
                  "invalid unsigned count")
    return route, rows


def _changed(a, b, inputs):
    ra, rb = a[0], b[0]
    diff = sum((ra[i] == ra[j]) != (rb[i] == rb[j]) for i, j in combinations(inputs, 2))
    if diff == 0:
        base._require(a[1][-1] == b[1][-1] and
                      all(a[1][ra[u]] == b[1][rb[u]] for u in range(256)),
                      "role relabeling changed pooled predictions")
    return diff


def fit(addresses, soft, actual):
    """One isolated rotation. All ten maps receive pooled raw counts + 1."""
    support, teacher, counts = _evidence(addresses, soft, actual)
    maps, sharing, certs, traces = _maps(addresses, soft, support, teacher, counts)
    models = {a: _deploy(maps[a], counts, addresses, actual) for a in ARMS}
    inputs = sorted(counts)
    roles = {a: len(maps[a]) for a in ARMS}
    weights = {a: [sum(support[u] for u in g) for g in maps[a]] for a in ARMS}
    changed = {a: _changed(models["protect"], models[a], inputs)
               for a in ARMS if a != "protect"}
    direct_changed = {a: _changed(models["direct_protect"], models[a], inputs)
                      for a in ("direct_mean", "direct_ward")}
    strengths = {s: [min(t["n_u"], t["n_v"]) for t in trace] for s, trace in traces.items()}
    audit = dict(
        roles=roles, budget_ok={a: roles[a] == base.K for a in CONTEST},
        changed_pairs=changed, identical={a: n == 0 for a, n in changed.items()},
        direct_changed_pairs=direct_changed, sharing=sharing, certificates=certs,
        group_sizes={a: sorted(map(len, maps[a])) for a in ARMS},
        group_weights={a: sorted(weights[a]) for a in ARMS},
        shuffle_weight_delta=sorted(y - x for x, y in
                                    zip(weights["protect"], weights["shuffle"])),
        support_histogram=dict(Counter(map(str, support))), supported=len(inputs),
        min_support=min(support[u] for u in inputs), max_support=max(support),
        witnesses=len(traces["teacher"]), direct_witnesses=len(traces["direct"]),
        min_witness_support=min(strengths["teacher"], default=None),
        direct_min_witness_support=min(strengths["direct"], default=None),
        witness_support_histogram={s: dict(Counter(map(str, ns))) for s, ns in strengths.items()},
        _private=dict(support=support, witnesses=traces))
    return models, audit


def _oracle(values, method):
    """Independent tiny-fixture oracle. Explicit outcomes and all legal merges."""
    def answer(y, i, j):
        return ((y // (1 << i)) % 2) + 2 * ((y // (1 << j)) % 2)

    def pair_rows(actual):
        return [tuple(Fraction(4 + sum(answer(y, i, j) == a for y in actual),
                               16 + len(actual)) for a in range(4))
                for i, j in combinations(range(4), 2)]

    def enumerated(g):
        obs = [v for u in g for v in values[u]]
        loss = Fraction(0)
        for (i, j), p in zip(combinations(range(4), 2), pair_rows(obs)):
            for y in obs:
                loss += sum((x - int(answer(y, i, j) == a))**2 for a, x in enumerate(p))
        return loss

    if method == "mean":
        classes = {}
        for u, obs in sorted(values.items()):
            p = tuple(Fraction(1 + obs.count(v), 16 + len(obs)) for v in range(16))
            classes.setdefault(p, []).append(u)
        groups = sorted(map(tuple, classes.values()))
        profile = {u: pair_rows(obs) for u, obs in values.items()}
        dist = {(u, v): sum((x-y)**2 for a, b in zip(profile[u], profile[v])
                            for x, y in zip(a, b)) / 6
                for u in values for v in values if u != v}

        def cost(a, b):
            return max(dist[u, v] for u in a for v in b)
    else:
        groups = [(u,) for u in sorted(values)]

        def cost(a, b):
            return enumerated(a + b) - enumerated(a) - enumerated(b)

    while len(groups) > 16:
        _, a, b = min((cost(a, b), a, b) for a, b in combinations(groups, 2))
        groups.remove(a)
        groups.remove(b)
        groups.append(tuple(sorted(a + b)))
        groups.sort()
    return tuple(groups), enumerated


def checks():
    """Artificial counts only. No input files or experiment keys."""
    checked = 0

    def verify(ok):
        nonlocal checked
        if not ok:
            raise AssertionError("159 role check at index " + str(checked))
        checked += 1

    def counts(obs):
        return tuple(obs.count(y) for y in range(16))

    singleton = _pooled(counts([0]))
    old = base._weighted((0, 1), {0: singleton, 1: singleton}, [1, 1])
    current = _pooled(counts([0, 0]))
    verify(Fraction(old[0], sum(old)) == Fraction(2, 17))
    verify(Fraction(current[0], sum(current)) == Fraction(3, 18))
    verify(_loss(counts([0, 0])) < 2 * _loss(counts([0])))
    verify(base._exact({0: singleton, 1: current}, [1, 2])[0] == ((0,), (1,)))

    # All lower-order pair marginals of these distinct laws agree. Test that
    # joint exact sharing keeps the two apart despite their zero mean-link cost.
    even = [v for v in range(16) if v.bit_count() % 2 == 0]
    odd = [v for v in range(16) if v.bit_count() % 2]
    audit = base._exact({0: _pooled(counts(even)), 1: _pooled(counts(odd))}, [8, 8])[1]
    verify(audit["marginal_only_pairs"] == 1 and audit["exact_roles"] == 2)

    # Reversed insertion order makes tie handling observable. Compare both
    # controls to a fresh exhaustive enumeration at every step.
    distinct = {u: [u % 16] * (u // 16 + 1) for u in reversed(range(19))}
    distinct[19] = [1, 0, 5]
    distinct[20] = [0]
    repeated = {u: [3] for u in reversed(range(18))}
    for values in (distinct, repeated):
        raw = {u: counts(obs) for u, obs in values.items()}
        direct = {u: _pooled(r) for u, r in raw.items()}
        support = [sum(raw[u]) for u in range(len(values))]
        initial, _ = base._exact(direct, support)
        slow, _ = _oracle(values, "mean")
        verify(base._cluster(initial, direct, support, "mean") == slow)
        slow, enumerate_loss = _oracle(values, "greedy")
        verify(_greedy(raw) == slow)
        for g in (*slow, tuple(values)):
            verify(_loss(base._sum(raw[u] for u in g)) == enumerate_loss(g))

    addresses = [u for u in distinct for _ in distinct[u]]
    actual = [v for obs in distinct.values() for v in obs]
    soft = [tuple(1 + 31 * int(i == v) for i in range(16)) for v in actual]
    models, audit = fit(addresses, soft, actual)
    # Directly compare the heads that existed in 158 and the replay arm.
    old_models, _ = base.fit(addresses, soft, actual)
    verify(models["protect"] == old_models["fixed"])
    for arm in ("mean", "ward", "direct_protect", "direct_ward", "shuffle", "U"):
        verify(models[arm][0] == old_models[arm][0])
    verify(audit["budget_ok"]["protect"] and audit["budget_ok"]["direct_mean"])
    for route, rows in models.values():
        verify(route[255] == len(rows) - 1 and rows[-1] == _pooled(counts(actual)))
        verify(all(sum(r) >= 17 and min(r) >= 1 for r in rows))
    inputs = [0, 1, 2]
    a = _deploy(((0, 1), (2,)), {i: counts([i]) for i in inputs}, inputs, inputs)
    b = _deploy(((2,), (0, 1)), {i: counts([i]) for i in inputs}, inputs, inputs)
    c = _deploy(((0,), (1, 2)), {i: counts([i]) for i in inputs}, inputs, inputs)
    verify(_changed(a, b, inputs) == 0 and _changed(a, c, inputs) == 2)
    small, audit = fit([0, 1], [soft[0], soft[0]], [0, 0])
    verify(not any(audit["budget_ok"].values()))
    verify(small["direct_mean"][1][0] == current)
    return checked
