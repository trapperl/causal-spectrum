"""Study 158. Integer fits on anonymous training windows only.

fit(addresses, soft, actual) returns models and an audit dictionary. A model
is (route, rows), where route[u] indexes a joint count row. The final row is
the fallback. The caller owns serialization, data isolation and scoring.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from heapq import heappop, heappush
from itertools import combinations
from math import gcd, lcm
from random import Random


K = 16
PAIRS = tuple(combinations(range(4), 2))
_CELLS = tuple(tuple(v for v in range(16)
                     if ((v >> i) & 1) + 2 * ((v >> j) & 1) == a)
               for i, j in PAIRS for a in range(4))


class InsufficientRoles(ValueError):
    """Fewer than 16 distinct joint teacher rows before forced compression."""


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _marginal(row):
    return tuple(row[a] + row[b] + row[c] + row[d] for a, b, c, d in _CELLS)


def _normal(row):
    divisor = gcd(*row)
    return tuple(x // divisor for x in row)


def _sum(rows):
    return tuple(map(sum, zip(*rows)))


def _weighted(group, rows, support):
    """Weight normalized inputs by window count, never by pseudo-count mass."""
    denom = lcm(*(sum(rows[u]) for u in group))
    bins = [0] * 16
    for u in group:
        row = rows[u]
        scale = support[u] * (denom // sum(row))
        for j, value in enumerate(row):
            bins[j] += scale * value
    return _normal(bins)


def _blend(a, b):
    na, nb = sum(a), sum(b)
    return _normal(tuple(x * nb + y * na for x, y in zip(a, b)))


def _exact(rows, support):
    joint, pairs = defaultdict(list), Counter()
    for u in sorted(rows):
        row = rows[u]
        joint[_normal(row)].append(u)
        pairs[_normal(_marginal(row))] += 1
    groups = tuple(sorted(tuple(g) for g in joint.values()))
    # Rebuild each shared row using all original multiplicities.
    for g in groups:
        shared = _weighted(g, rows, support)
        for u in g:
            _require(_normal(rows[u]) == shared and
                     _normal(_marginal(rows[u])) == _normal(_marginal(shared)),
                     "exact sharing changed a joint or marginal answer")
    same = sum(len(g) * (len(g) - 1) // 2 for g in groups)
    same_pairs = sum(n * (n - 1) // 2 for n in pairs.values())
    _require(sum(support[u] for g in groups for u in g) == sum(support),
             "lost window multiplicity")
    return groups, dict(supported=len(rows), exact_roles=len(groups),
                        rows_saved=len(rows) - len(groups), joint_equal_pairs=same,
                        marginal_only_pairs=same_pairs - same, marginal_roles=len(pairs),
                        checked_windows=sum(support))


def _profile(row):
    return _marginal(row), sum(row)


def _distances(pa, pb):
    """Six squared probability distances with one common denominator."""
    a, da = pa
    b, db = pb
    squares = [(x * db - y * da) ** 2 for x, y in zip(a, b)]
    return tuple(sum(squares[j:j+4]) for j in range(0, 24, 4)), (da * db) ** 2


def _ratio(cost):
    return [cost.numerator, cost.denominator]


def _edge(kind, pa, pb, na, nb):
    ds, den = _distances(pa, pb)
    if kind == "protect":
        value = max(ds)
        return Fraction(value, den), ds.index(value)
    if kind == "mean":
        return Fraction(sum(ds), 6 * den), None
    return Fraction(sum(ds) * na * nb, 6 * den * (na + nb)), None


def _cluster(initial, rows, support, kind, witnesses=None):
    """Exact rational min heap. Sorted member tuples implement both tie rules."""
    heap, cache, active = [], {}, {}
    profiles = {u: _profile(row) for u, row in rows.items()}
    for g in initial:
        active[g] = (profiles[g[0]], sum(support[u] for u in g))

    def add(a, b, saved=None):
        if b < a:
            a, b = b, a
        if saved is None:
            pa, na = active[a]
            pb, nb = active[b]
            cost, question = _edge(kind, pa, pb, na, nb)
            saved = (cost, (a[0], b[0], question))
        if kind != "ward":
            cache[a, b] = saved
        heappush(heap, (saved[0], a, b))

    def drop(a, b):
        return cache.pop((a, b) if a < b else (b, a))

    for a, b in combinations(initial, 2):
        add(a, b)
    while len(active) > K:
        cost, a, b = heappop(heap)
        if a not in active or b not in active:
            continue
        if kind != "ward":
            _, (u, v, question) = drop(a, b)
            # Each cross-spelling pair is revisited at most once per fit.
            if witnesses is not None:
                _require((u in a and v in b) or (v in a and u in b),
                         "witness not across selected clusters")
                ds, den = _distances(profiles[u], profiles[v])
                _require(Fraction(ds[question], den) == cost, "wrong witness cost")
                for i in a:
                    for j in b:
                        ds, den = _distances(profiles[i], profiles[j])
                        _require(max(ds) * cost.denominator <= cost.numerator * den,
                                 "incorrect complete-link maximum")
                witnesses.append(dict(u=u, v=v, question=question, distance=_ratio(cost),
                                      n_u=support[u], n_v=support[v]))
        del active[a], active[b]
        merged = tuple(sorted(a + b))
        if kind == "ward":
            # Recompute only the new centroid. n is the true window count.
            profile = _profile(_weighted(merged, rows, support))
            active[merged] = (profile, sum(support[u] for u in merged))
        else:
            active[merged] = None
        for other in active:
            if other == merged:
                continue
            if kind == "ward":
                add(merged, other)
            else:
                x, y = drop(a, other), drop(b, other)
                # Preserve the largest distance. Use the smallest witness on ties.
                best = x if x[0] > y[0] or (x[0] == y[0] and x[1] < y[1]) else y
                add(merged, other, best)
    return tuple(sorted(active))


def _model(groups, row):
    route = [len(groups)] * 256
    for index, group in enumerate(groups):
        for u in group:
            route[u] = index
    all_inputs = tuple(u for group in groups for u in group)
    return tuple(route), tuple(row(g) for g in (*groups, all_inputs))


def _certificate(groups, model, rows):
    """Recompute the final within-role diameter and actual centroid maximum."""
    worst = bound = Fraction(0)
    member = {u: _profile(row) for u, row in rows.items()}
    for g, row in zip(groups, model[1]):
        center = _profile(row)
        local = error = Fraction(0)
        for u, v in combinations(g, 2):
            ds, den = _distances(member[u], member[v])
            local = max(local, Fraction(max(ds), den))
        for u in g:
            ds, den = _distances(member[u], center)
            error = max(error, Fraction(max(ds), den))
        _require(error <= local, "centroid outside role certificate")
        worst, bound = max(worst, error), max(bound, local)
    return dict(diameter_squared=_ratio(bound), max_centroid_squared=_ratio(worst),
                checked_roles=len(groups))


def _identity(addresses, soft, model):
    """Check all ordered pairs of fit answers by grouping equal bin values."""
    route, rows = model
    hist = [[[0] * 48 for _ in range(24)] for _ in rows[:-1]]
    for u, t in zip(addresses, soft):
        for h, x in zip(hist[route[u]], _marginal(t)):
            h[x] += 1
    for role, row in zip(hist, rows):
        n = sum(role[0])
        _require(sum(row) == 47 * n, "incorrect role weight")
        for h, total in zip(role, _marginal(row)):
            values = [(x, w) for x, w in enumerate(h) if w]
            _require(sum(x * w for x, w in values) == total, "incorrect centroid")
            # The pair sum is ordered, including same-window draws.
            pairs = 2 * sum(a * b * (x-y)**2
                            for (x, a), (y, b) in combinations(values, 2))
            residual = sum(w * (n*x - total)**2 for x, w in values)
            _require(n * pairs == 2 * residual, "pairwise-loss identity failed")
    return 6 * len(hist)


def _modes(row):
    a = _marginal(row)
    return tuple(max(range(4), key=a[j:j+4].__getitem__) for j in range(0, 24, 4))


def _decisions(a, b, inputs, support):
    ma, mb = [list(map(_modes, m[1])) for m in (a, b)]
    changed, weighted = [0]*6, [0]*6
    for u in inputs:
        for q, (i, j) in enumerate(zip(ma[a[0][u]], mb[b[0][u]])):
            if i != j:
                changed[q] += 1
                weighted[q] += support[u]
    return dict(spellings_by_question=changed, fit_windows_by_question=weighted)


def fit(addresses, soft, actual):
    """Build the three students and controls. Never pass confirmation data here."""
    _require(len(addresses) == len(soft) == len(actual) > 0, "unaligned fit rows")
    support = [0] * 256
    sums, counts = {}, {}
    for u, t, v in zip(addresses, soft, actual):
        _require(type(u) is int and 0 <= u < 256 and type(v) is int and 0 <= v < 16,
                 "invalid address or outcome")
        _require(len(t) == 16 and all(type(x) is int and x >= 1 for x in t)
                 and sum(t) == 47, "invalid teacher histogram")
        if not support[u]:
            sums[u], counts[u] = [0]*16, [0]*16
        support[u] += 1
        counts[u][v] += 1
        for j, x in enumerate(t):
            sums[u][j] += x
    inputs = sorted(sums)
    initial, shared = _exact(sums, support)
    if len(initial) < K:
        raise InsufficientRoles("fewer than 16 distinct exact teacher rows")

    def teacher_row(g):
        return _sum(sums[u] for u in g)

    def actual_row(g):
        return tuple(x+1 for x in _sum(counts[u] for u in g))

    models = {"U": _model([(u,) for u in inputs], teacher_row),
              "prior": ((0,)*256, (_sum(counts.values()),))}
    direct = {u: actual_row((u,)) for u in inputs}
    direct_initial, direct_shared = _exact(direct, support)
    witnesses, certs = [], {}
    for kind in ("protect", "mean", "ward"):
        groups = _cluster(initial, sums, support, kind,
                          witnesses if kind == "protect" else None)
        models[kind] = _model(groups, teacher_row)
        certs[kind] = _certificate(groups, models[kind], sums)
        certs[kind]["swap_questions_checked"] = _identity(addresses, soft, models[kind])
        _require(all(max(row) < (1 << 32) for row in models[kind][1]),
                 "primary row exceeds unsigned 32-bit storage")
        if kind == "protect":
            protected = groups
    for kind in ("protect", "ward"):
        groups = _cluster(direct_initial, direct, support, kind)
        models["direct_" + kind] = _model(groups, lambda g: _weighted(g, direct, support))

    protect = models["protect"]
    fixed = models["fixed"] = _model(protected, actual_row)
    models["blend"] = (protect[0], tuple(_blend(a, b)
                                         for a, b in zip(protect[1], fixed[1])))
    ids = [protect[0][u] for u in inputs]
    Random(15803).shuffle(ids)
    shuffled = tuple(tuple(u for u, j in zip(inputs, ids) if j == i) for i in range(K))
    _require(list(map(len, shuffled)) == list(map(len, protected)), "shuffle sizes")
    models["shuffle"] = _model(shuffled, teacher_row)
    deltas = [sum(support[u] for u in b) - sum(support[u] for u in a)
              for a, b in zip(protected, shuffled)]
    changed, decisions = {}, {}
    for arm in ("mean", "ward"):
        a, b = protect[0], models[arm][0]
        changed[arm] = sum((a[i] == a[j]) != (b[i] == b[j])
                           for i, j in combinations(inputs, 2))
        decisions[arm] = _decisions(protect, models[arm], inputs, support)
    strengths = [min(w["n_u"], w["n_v"]) for w in witnesses]
    diagnostics = dict(
        changed_pairs=changed, decisions=decisions,
        support_histogram=dict(Counter(str(support[u]) for u in inputs)),
        min_witness_support=min(strengths, default=None),
        witness_support_histogram=dict(Counter(map(str, strengths))),
        witnesses=len(witnesses), certificates=certs,
        sharing={"teacher": shared, "direct": direct_shared},
        direct_roles=min(K, len(direct_initial)), shuffle_weight_delta=deltas,
        _private=dict(support=support, witnesses=witnesses))
    return models, diagnostics


def checks():
    """Artificial rows only. No file access or dependence on any photograph."""
    n = 0

    def verify(ok):
        nonlocal n
        if not ok:
            raise AssertionError("role check failed at index " + str(n))
        n += 1

    fair = (1,) * 16
    focused = tuple(7 if v % 4 in (0, 3) else 1 for v in range(16))
    diffuse = tuple(9 if v in (0, 15) else 1 for v in range(16))
    for law, expected in ((focused, [Fraction(9, 64)] + [Fraction(0)]*5),
                          (diffuse, [Fraction(1, 16)]*6)):
        a, b = _profile(fair), _profile(law)
        ds, den = _distances(a, b)
        verify([Fraction(v, den) for v in ds] == expected)
        verify(_edge("protect", a, b, 2, 3)[0] == max(expected))
        verify(_edge("mean", a, b, 2, 3)[0] == sum(expected) / 6)
        verify(_edge("ward", a, b, 2, 3)[0] == sum(expected) / 5)
    verify(_modes(fair) == (0,)*6)
    for v in range(16):
        row = tuple(int(x == v) for x in range(16))
        verify(_modes(row) == tuple(((v >> i) & 1) | (((v >> j) & 1) << 1)
                                    for i, j in PAIRS))

    parity = tuple(1 + 2*(v.bit_count() % 2) for v in range(16))
    groups, audit = _exact({1: fair, 0: tuple(2*x for x in fair), 2: parity},
                           [3, 2, 7])
    verify(groups == ((0, 1), (2,)))
    verify(audit["joint_equal_pairs"] == 1 and audit["marginal_only_pairs"] == 2)
    # Equal-cost heap entries must be ordered by addresses, not insertion order.
    tied = {u: fair for u in reversed(range(18))}
    for method in ("protect", "mean", "ward"):
        result = _cluster(tuple((u,) for u in tied), tied, [1]*18, method)
        verify(result[0] == (0, 1, 2))
    direct = {0: (2,) + (1,)*15, 1: (1, 3) + (1,)*14}
    row = _weighted((0, 1), direct, [1, 2])
    verify(Fraction(row[0], sum(row)) == (Fraction(2, 17) + Fraction(2, 18)) / 3)
    verify(Fraction(row[1], sum(row)) == (Fraction(1, 17) + Fraction(6, 18)) / 3)

    def spike(v):
        return tuple(1 + 31*int(x == v) for x in range(16))

    inputs = list(range(18)) + [0]
    targets = list(range(16)) + [0, 1, 1]
    soft = [spike(v) for v in targets]
    models, diag = fit(inputs, soft, targets)
    verify(diag["sharing"]["teacher"]["exact_roles"] == 17)
    verify(diag["witnesses"] == 1)
    verify(diag["direct_roles"] == 16)
    for arm in ("protect", "mean", "ward"):
        route, rows = models[arm]
        verify(route[255] == 16 and len(rows) == 17 and route[1] == route[17])
        verify(rows[-1] == _sum(soft))
        verify(diag["certificates"][arm]["swap_questions_checked"] == 96)
    verify(models["U"][0][255] == 18)
    verify(models["fixed"][0] == models["protect"][0] == models["blend"][0])
    for a, b, c in zip(models["protect"][1], models["fixed"][1], models["blend"][1]):
        verify(all(2 * z * sum(a) * sum(b) == (x * sum(b) + y * sum(a)) * sum(c)
                   for x, y, z in zip(a, b, c)))
    try:
        fit([0], [spike(0)], [0])
    except InsufficientRoles:
        verify(True)
    else:
        raise AssertionError("short teacher table accepted")
    return n
