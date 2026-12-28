"""Context walk and matched controls for 160. No teacher or file access.

Each returned row is a vector of integer numerators with implicit denominator
sum(row). Normalization and averaging in the fit are exact. The only rounding
here is the display of aggregate own-pattern weights in billionths.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations
from math import gcd, lcm
from random import Random


_BINS = ((0, "0"), (15, "1-15"), (31, "16-31"), (63, "32-63"),
         (127, "64-127"), (None, "128+"))
_NAMES = tuple("N_" + str(b) for b in range(4))


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _reduce(row):
    d = gcd(*row)
    _require(d > 0 and min(row) >= 0, "invalid profile")
    return tuple(x // d for x in row)


def _mix(terms, bits):
    """Each term is (integer mass, unnormalized histogram)."""
    terms = [(m, row, sum(row)) for m, row in terms if m]
    common = lcm(*(n for _, _, n in terms))
    row = [0]*16
    for m, counts, n in terms:
        scale = m * (common // n)
        for y, count in enumerate(counts):
            row[y] += scale * count
    total = common * sum(m for m, _, _ in terms)
    _require(total > 0 and sum(row) == total, "mixed row normalization")
    bits[0] = max(bits[0], total.bit_length())
    return _reduce(row)


def _keys(width, keep):
    """Bank-independent combinatorics rebuilt locally for this rotation."""
    result = []
    for positions in combinations(range(width), keep):
        mask = sum(1 << i for i in positions)
        members = defaultdict(list)
        for v in range(1 << width):
            members[v & mask].append(v)
        result.append((mask, dict(members)))
    return result


class _Pool:
    """A single donor fold and oriented side, in original-index order."""
    def __init__(self, records, width=8):
        self.slots = [(v, y) for _, v, y in sorted(records)]
        self.by = [[0]*16 for _ in range(1 << width)]
        self.total = [0]*16
        for v, y in self.slots:
            self.by[v][y] += 1
            self.total[y] += 1
        self.n = [sum(row) for row in self.by]
        self.used = [v for v, n in enumerate(self.n) if n]


class _Bank:
    """Two fitting folds. One raw joint histogram per nonempty partial key."""
    def __init__(self, pools, keys):
        self.pools = pools
        self.by = [tuple(map(sum, zip(*rows))) for rows in zip(*(p.by for p in pools))]
        self.n = [sum(row) for row in self.by]
        self.total = tuple(map(sum, zip(*self.by)))
        self.size = sum(self.total)
        _require(self.size > 0, "empty donor bank")
        self.columns = []
        for mask, members in keys:
            table = {}
            for key, addresses in members.items():
                hist = tuple(map(sum, zip(*(self.by[v] for v in addresses))))
                table[key] = (sum(hist), hist, addresses)
            _require(sum(t[0] for t in table.values()) == self.size, "context mass")
            self.columns.append((mask, table))

    def row(self, u, bits, only_c=False):
        """Weights per donor *window*, on one integer scale per bank and u."""
        keys = [table[u & mask] for mask, table in self.columns]
        common = lcm(*(n or self.size for n, _, _ in keys))
        den = common * len(keys)
        c, h, weights = [0]*16, [0]*16, [0]*len(self.by)
        empty = 0
        for n, hist, members in keys:
            if n == 0:
                # An empty context gets its full vote spread over every donor.
                empty += 1
                n, hist, members = self.size, self.total, range(len(self.by))
            scale = common // n
            for y, count in enumerate(hist):
                c[y] += scale * count
            for v in members:
                weights[v] += scale
        _require(sum(c) == den and
                 sum(w * n for w, n in zip(weights, self.n)) == den,
                 "context row normalization")
        bits[0] = max(bits[0], den.bit_length())
        if not only_c:
            # H ignores empty keys. Each nonempty key contributes its raw count.
            h = [sum(hist[y] for _, hist, _ in keys) for y in range(16)]
        return c, h, weights, den, empty

    def neutral(self, u, weights, den, bits):
        """Keep self mass. Move each remaining pool's mass to its raw mean."""
        terms = []
        own = 0
        for pool in self.pools:
            own += weights[u] * pool.n[u]
            size = len(pool.slots) - pool.n[u]
            if size:
                off = [a-b for a, b in zip(pool.total, pool.by[u])]
                _require(sum(off) == size, "neutral pool size")
                mass = sum(weights[v] * pool.n[v] for v in pool.used if v != u)
                terms.append((mass, off))  # includes zero-weight donor slots in off
        _require(own == weights[u] * self.n[u], "own-pattern weight changed")
        _require(own + sum(m for m, _ in terms) == den, "neutral row mass")
        terms.append((own, self.by[u]))
        return _mix(terms, bits), own


def _shuffled(u, work, pools, streams, expected, bits):
    """Reuse each assignment in both eligible banks via linearity.

    Accumulate the query-weighted scales per donor fold and address first.
    Re-binning a shuffled outcome at its original donor address then requires
    one addition of that address's weight per slot, including zero weights.
    """
    common = lcm(*(den for _, _, _, den in work))
    total = common * sum(q for _, q, _, _ in work)
    bits[0] = max(bits[0], total.bit_length())
    weights = {}
    for g, _ in pools:
        if g in weights:
            continue
        eligible = [(q * (common // den), row)
                    for f, q, row, den in work if f != g]
        if eligible:
            weights[g] = [sum(scale * row[v] for scale, row in eligible)
                          for v in range(256)]
    result = [[0]*16 for _ in streams]
    reconstructed = [0]*16
    for (g, _), pool in pools.items():
        if g not in weights:
            continue
        w = weights[g]
        for v in pool.used:
            for y, count in enumerate(pool.by[v]):
                reconstructed[y] += count * w[v]
        slots = [w[v] for v, _ in pool.slots if v != u]
        values = [y for v, y in pool.slots if v != u]
        for rng, output in zip(streams, result):
            for y, count in enumerate(pool.by[u]):
                output[y] += w[u] * count
            assigned = values.copy()
            rng.shuffle(assigned)
            for weight, y in zip(slots, assigned):
                output[y] += weight
    _require(sum(reconstructed) == total and _reduce(reconstructed) == expected,
             "combined donor weights do not reconstruct C")
    _require(all(sum(row) == total for row in result), "shuffled row mass")
    return tuple(_reduce(row) for row in result)


def _display(weight, n):
    if not n:
        return None
    return (2 * 10**9 * weight.numerator + weight.denominator * n) // (2 * weight.denominator * n)


def profiles(addresses, actual, ids, folds, fold, *, only_c=False, shuffles=True):
    """Build fit profiles. Study 161 uses only the deterministic tables."""
    _require(len(addresses) == len(actual) == len(ids) == len(folds) > 0,
             "unaligned operator inputs")
    _require(type(fold) is int and 0 <= fold < 4 and
             set(folds) == set(range(4)) - {fold}, "invalid fitting folds")
    _require(len(set(ids)) == len(ids), "duplicate window")
    sides, owners, freq = defaultdict(list), {}, defaultdict(Counter)
    for u, y, i, g in zip(addresses, actual, ids, folds):
        _require(type(u) is int and 0 <= u < 256 and type(y) is int and 0 <= y < 16
                 and type(i) is int and i >= 0 and type(g) is int, "invalid window")
        _require(owners.setdefault(i // 2, g) == g, "source crosses folds")
        sides[g, i % 2].append((i, u, y))
        freq[u][g] += 1
    pools = {key: _Pool(sides[key]) for key in sorted(sides)}
    keys = _keys(8, 4)
    banks = {f: _Bank([p for (g, _), p in pools.items() if g != f], keys)
             for f in sorted(set(folds))}
    seeds = [] if only_c or not shuffles else [160100 + 1000 * fold + b for b in range(4)]
    streams = [Random(seed) for seed in seeds]
    names = ("C",) if only_c else ("C", "H", "N0", *_NAMES[:len(seeds)])
    out = {name: {} for name in names}
    bins = [[0, Fraction(), Fraction()] for _ in _BINS]
    bits = [0]
    empty_contexts = empty_h = bank_queries = balance = 0
    previous = {f: {} for f in banks}
    for u in sorted(freq):
        terms = {"C": [], "H": [], "N0": []}
        work = []
        for f, q in sorted(freq[u].items()):
            bank = banks[f]
            c, h, weights, den, empty = bank.row(u, bits, only_c)
            bank_queries += 1
            empty_contexts += q * empty
            terms["C"].append((q, c))
            n = bank.n[u]
            if n:
                # W_uv = n_v * weights[v] / den. Cancel n_u*n_v to check balance.
                for v, (other, scale) in previous[f].items():
                    a, b = weights[v] * scale, other[u] * den
                    _require(a == b, "reversibility")
                    bits[0] = max(bits[0], a.bit_length())
                    balance += 1
                previous[f][u] = weights, den
            bucket = next(i for i, (upper, _) in enumerate(_BINS) if upper is None or n <= upper)
            bins[bucket][0] += q
            bins[bucket][1] += Fraction(q * n * weights[u], den)
            if not only_c:
                if not sum(h):
                    h = bank.total
                    empty_h += q
                n0, own = bank.neutral(u, weights, den, bits)
                bins[bucket][2] += Fraction(q * own, den)
                terms["N0"].append((q, n0))
                terms["H"].append((q, h))
                if streams:
                    work.append((f, q, weights, den))
        out["C"][u] = _mix(terms["C"], bits)
        if not only_c:
            out["H"][u] = _mix(terms["H"], bits)
            out["N0"][u] = _mix(terms["N0"], bits)
            if streams:
                shuffled = _shuffled(u, work, pools, streams, out["C"][u], bits)
                for name, row in zip(_NAMES, shuffled):
                    out[name][u] = row
    support_bins = []
    for (_, label), (n, c, n0) in zip(_BINS, bins):
        _require(only_c or c == n0, "binned own mass differs")
        bits[0] = max(bits[0], (2 * 10**9 * c.numerator + c.denominator * n).bit_length())
        support_bins.append(dict(label=label, queries=n, mean_C_per_billion=_display(c, n),
                                 mean_N0_per_billion=None if only_c else _display(n0, n)))
    _require(sum(row["queries"] for row in support_bins) == len(ids), "lost queries")
    widths = {k: max(sum(row).bit_length() for row in rows.values()) for k, rows in out.items()}
    return out, dict(windows=len(ids), supported=len(freq), support_bins=support_bins,
                     bank_query_patterns=bank_queries, empty_contexts=empty_contexts,
                     query_contexts=len(keys) * len(ids), empty_H=None if only_c else empty_h,
                     balance_checks=balance, own_weight_checks=0 if only_c else bank_queries,
                     profile_bits=widths, max_integer_bits=max(bits[0], *widths.values()),
                     n_seeds=seeds)


def checks():
    """Exact references on invented discrete tables and a tiny three-fold bank."""
    from math import comb

    bits = [0]
    passed = 0

    def verify(ok):
        nonlocal passed
        if not ok:
            raise AssertionError("160 operator check " + str(passed))
        passed += 1

    def tiny(values, width, keep):
        return _Bank([_Pool([(i, v, y) for i, (v, y) in enumerate(values)], width)],
                     _keys(width, keep))

    def explicit(values, width, keep):
        # Construct the literal M and W on all positive rows and columns.
        patterns = sorted(set(v for v, y in values))
        count = Counter(v for v, y in values)
        masks = [m for m in range(1 << width) if m.bit_count() == keep]
        cols = sorted({(m, v & m) for v in patterns for m in masks})
        matrix = {v: [count[v] * int((v & m) == z) for m, z in cols] for v in patterns}
        totals = list(map(sum, zip(*matrix.values())))
        r = {v: sum(matrix[v]) for v in patterns}
        w = {(u, v): sum(Fraction(a * b, r[u] * c)
                         for a, b, c in zip(matrix[u], matrix[v], totals))
             for u in patterns for v in patterns}
        bank = tiny(values, width, keep)
        for u in patterns:
            c, h, weights, d, empty = bank.row(u, bits)
            verify(not empty and sum(w[u, v] for v in patterns) == 1)
            for v in patterns:
                verify(r[u] * w[u, v] == r[v] * w[v, u])
                verify(Fraction(weights[v] * count[v], d) == w[u, v])
            for y in range(16):
                p = sum(w[u, v] / count[v] for v, z in values if z == y)
                verify(Fraction(c[y], d) == p)
                verify(h[y] == sum(comb(width - (u ^ v).bit_count(), keep)
                                   for v, z in values if z == y))
        return bank

    bank = explicit([(v, int(v == 1)) for v in (0, 0, 1, 2, 2, 2)], 2, 1)
    c, h, _, _, _ = bank.row(0, bits)
    verify(Fraction(c[1], sum(c)) == Fraction(1, 6))
    verify(Fraction(h[1], sum(h)) == Fraction(1, 8))
    balanced = explicit([(v, v) for v in range(4)], 2, 1)
    for v in range(4):
        c, h, _, _, _ = balanced.row(v, bits)
        verify(_reduce(c) == _reduce(h))
    explicit([(v, (v + j) % 5) for v in range(16) for j in range(v % 3 + 1)], 4, 2)

    # Exactly one missing four-position key. Its vote must not be discarded.
    data = [(1, 1), (1, 1), (2, 0), (4, 0), (8, 0)]
    c, h, weights, d, empty = tiny(data, 8, 4).row(0, bits)
    verify(empty == 1)
    event = Fraction()
    for mask in range(256):
        if mask.bit_count() == 4:
            group = [y for v, y in data if mask & v == 0] or [y for _, y in data]
            event += Fraction(sum(group), 70*len(group))
    verify(Fraction(c[1], d) == event)
    verify(Fraction(weights[1]*2, d) == event)

    # Own weight 1/2. The three borrowed slots include a zero-weight donor.
    bank = tiny([(0, 0), (1, 1), (2, 0), (3, 0)], 2, 1)
    n0, own = bank.neutral(0, [4, 3, 1, 0], 8, bits)
    avg = sum(Fraction(3*x + y, 8) for x, y, z in permutations((1, 0, 0))) / 6
    verify(own == 4 and Fraction(n0[1], sum(n0)) == avg == Fraction(1, 6))
    for data, w, d in (([(0, 1)], [2, 0, 0, 0], 2), ([(0, 1), (1, 0)], [2, 3, 0, 0], 5)):
        n0, own = tiny(data, 2, 1).neutral(0, w, d, bits)
        verify(Fraction(n0[1], sum(n0)) == Fraction(own, d) == Fraction(2, d))

    # Independent slot-by-slot reference using direct window comparisons.
    # Reverse the physical order to expose any dependence on insertion order.
    ids = list(range(24))
    a = [(0, 1, 2, 7)[(i // 2 + i % 2) % 4] for i in ids]
    a[1] = 255  # all keys empty for this query
    y = [(i * 7 + 3) % 16 for i in ids]
    f = [i // 8 for i in ids]
    out, diag = profiles(a[::-1], y[::-1], ids[::-1], f[::-1], 3)
    plain, _ = profiles(a, y, ids, f, 3, only_c=True)
    fixed, audit = profiles(a, y, ids, f, 3, shuffles=False)
    verify(fixed == {k: out[k] for k in ("C", "H", "N0")} and not audit["n_seeds"])
    verify(plain == {"C": out["C"]} and diag["empty_H"] == 1)
    verify(diag["empty_contexts"] >= 70)
    rngs = [Random(163100 + k) for k in range(4)]
    for u in sorted(set(a)):
        queries = [i for i in ids if a[i] == u]
        assigned = [y.copy() for _ in rngs]
        for g in range(3):
            if not any(f[i] != g for i in queries):
                continue
            for side in range(2):
                slots = [i for i in ids if f[i] == g and i % 2 == side and a[i] != u]
                for rng, row in zip(rngs, assigned):
                    vals = [y[i] for i in slots]
                    rng.shuffle(vals)
                    for j, val in zip(slots, vals):
                        row[j] = val
        ref = {k: [Fraction() for _ in range(16)] for k in out}
        for i in queries:
            allowed = [j for j in ids if f[i] != f[j]]
            votes = Counter()
            overlap = []
            for mask in range(256):
                if mask.bit_count() != 4:
                    continue
                matches = [j for j in allowed if not (a[j] ^ u) & mask]
                overlap.extend(matches)
                for j in matches or allowed:
                    votes[j] += Fraction(1, 70 * len(matches or allowed))
            for j in overlap or allowed:
                ref["H"][y[j]] += Fraction(1, len(overlap or allowed))
            for j, mass in votes.items():
                ref["C"][y[j]] += mass
                pool = [j] if a[j] == u else [k for k in allowed if f[k] == f[j]
                                               and k % 2 == j % 2 and a[k] != u]
                for k in pool:
                    ref["N0"][y[k]] += mass / len(pool)
                for b, row in enumerate(assigned):
                    ref["N_" + str(b)][row[j]] += mass
        for arm in out:
            result = out[arm][u]
            verify(all(Fraction(x, sum(result)) == expected / len(queries)
                       for x, expected in zip(result, ref[arm])))

    constant, _ = profiles(a, [7]*len(y), ids, f, 3)
    verify(all(row[7] == sum(row) == 1 for rows in constant.values() for row in rows.values()))
    try:
        profiles(a, y, ids, f, 2)
    except ValueError:
        verify(True)
    else:
        raise AssertionError("accepted a held-out fold")
    return passed
