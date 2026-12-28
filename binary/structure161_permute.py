"""161. Conditional pair permutations on frozen evaluation routes only.

Routes and answers alternate left/right. Original order is fold 2 followed
by fold 3. A single shuffle per draw serves every candidate against a rival.
No fitted answers, photo access, map construction or persistence.
"""
from collections import defaultdict
import ctypes as ct
from fractions import Fraction
from itertools import accumulate
from math import lcm
from pathlib import Path
from time import perf_counter_ns as clock

from distill158_deploy import require


RIVALS = {"D": ("C", "H"), "C": ("D", "H", "N0"), "H": ("C", "D"), "N0": ("C",)}
GROUPS = 17  # includes fallback
CELLS = 2 * GROUPS
DRAWS = 7999
_lib = None


def load(path):
    global _lib
    lib = ct.CDLL(str(Path(path).resolve()))
    ptr, size = ct.c_void_p, ct.c_size_t
    lib.d161_permute.argtypes = [size, size, ptr, ptr, ptr, ptr, size, ptr,
                                 ct.c_uint64, size, ptr]
    lib.d161_permute.restype = ct.c_int
    lib.d161_rejection_check.argtypes = []
    lib.d161_rejection_check.restype = ct.c_int
    _lib = lib


def _validate(routes, actual, picks, split):
    n = len(picks)
    require(type(split) is int and 0 < split < n <= 16384, "invalid permutation panels")
    require(set(routes) == set(RIVALS), "wrong permutation maps")
    for seq, size, limit in ((picks, n, 2), (actual, 2*n, 16),
                             *((r, 2*n, GROUPS) for r in routes.values())):
        require(len(seq) == size and all(type(v) is int and 0 <= v < limit for v in seq),
                "invalid or unaligned permutation inputs")


def _strata(rival, split):
    groups = defaultdict(list)
    for i in range(len(rival)//2):
        groups[2 if i < split else 3, rival[2*i], rival[2*i+1]].append(i)
    return [groups[k] for k in sorted(groups)]


def _mobility(groups, candidate, actual):
    def varies(seq, members):
        return len({(seq[2*i], seq[2*i+1]) for i in members}) > 1

    varying = [g for g in groups if varies(candidate, g)]
    return dict(strata=len(groups), singleton_strata=sum(len(g) == 1 for g in groups),
                varying_routes_originals=sum(map(len, varying)),
                varying_routes_and_labels_originals=sum(len(g) for g in varying if varies(actual, g)))


def _sizes(route, picks):
    sizes = [0]*CELLS
    for i, r in enumerate(route):
        sizes[GROUPS*((i & 1) ^ picks[i//2]) + r] += 1
    require(sum(sizes[:GROUPS]) == sum(sizes[GROUPS:]) == len(picks), "wrong panel counts")
    return sizes


def _stream(routes, actual, picks, groups, names, seed, draws):
    """Return one integer common denominator and scaled Q by map and draw.

    Sum six ordered-match numerators inside each group first. A fixed routing
    fixes the m-1 denominators across all assignments, even for the rival.
    """
    n = len(picks)
    order = [i for group in groups for i in group]
    offset = list(accumulate(map(len, groups), initial=0))
    require(len(order) == n and all(len(routes[k]) == len(actual) == 2*n for k in names)
            and 0 <= draws <= DRAWS, "wrong permutation dimensions")
    result = (ct.c_uint32 * ((draws+1)*len(names)*CELLS))()
    rc = _lib.d161_permute(n, len(names), b''.join(bytes(routes[k]) for k in names),
                           bytes(actual), bytes(picks), (ct.c_uint16*n)(*order),
                           len(groups), (ct.c_uint16*len(offset))(*offset),
                           seed, draws, result)
    require(rc == 0, "permutation kernel failed")
    counts = {name: _sizes(routes[name], picks) for name in names}
    scale = lcm(*(m - 1 for sizes in counts.values() for m in sizes if m > 1))
    den = scale * 12*n
    scores = {}
    for j, name in enumerate(names):
        sizes = counts[name]
        if 1 in sizes:
            scores[name] = None
            continue
        weights = [scale//(m-1) if m else 0 for m in sizes]
        values = []
        for start in range(j*CELLS, len(result), len(names)*CELLS):
            row = result[start:start+CELLS]
            values.append(sum(w*x for w, x in zip(weights, row)))
        require(len(values) == draws+1 and 0 <= min(values) <= max(values) <= den,
                "invalid conditional Q")
        scores[name] = values
    return den, scores


def _rank(x, rival, den):
    if x is None or rival is None:
        return dict(observed=None, median=None, upper=None, e=None, p=None,
                    ties=None, all_tied=None)
    require(len(x) == len(rival) == DRAWS+1, "wrong rank sample size")
    observed = x[0] - rival[0]
    shuffled = sorted(a-b for a, b in zip(x[1:], rival[1:]))
    e = sum(v >= observed for v in shuffled)
    ties = shuffled.count(observed)

    def ratio(v):
        f = Fraction(v, den)
        return [f.numerator, f.denominator]

    return dict(observed=ratio(observed), median=ratio(shuffled[4000-1]),
                upper=ratio(shuffled[7950-1]), e=e, p=[1+e, DRAWS+1],
                ties=ties, all_tied=ties == DRAWS)


def test(routes, actual, picks, split):
    """Report eight directions. Charge stream_ns once per distinct seed."""
    _validate(routes, actual, picks, split)
    records = {}
    for seed, (rival, candidates) in enumerate(RIVALS.items(), start=16120):
        start = clock()
        groups = _strata(routes[rival], split)
        den, q = _stream(routes, actual, picks, groups, (rival, *candidates), seed, DRAWS)
        batch = {}
        for candidate in candidates:
            record = _rank(q[candidate], q[rival], den)
            record.update(seed=seed, max_bits=max(64, den.bit_length()),
                          mobility=_mobility(groups, routes[candidate], actual))
            batch[f"{candidate}_{rival}"] = record
        elapsed = clock()-start
        for record in batch.values():
            record["stream_ns"] = elapsed
        records.update(batch)
    return records


def _enumerate():
    """Independent direct ordered-pair oracle on all 3! 1! 2! 2! assignments."""
    from itertools import permutations, product

    routes = {"D": [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1],
              "C": [0, 0, 1, 1, 1, 1, 0, 0]*2}
    actual = [0, 15, 0, 2, 0, 0, 15, 1, 15, 15, 15, 7, 15, 4, 0, 5]
    picks = [0, 0, 1, 1, 1, 0, 0, 1]
    groups = _strata(routes["D"], 4)
    require(groups == [[0, 2, 3], [1], [4, 6], [5, 7]], "stratum or slot order")

    def direct(route, labels):
        total = Fraction(0)
        for half in range(2):
            addresses = [2*i + (half ^ b) for i, b in enumerate(picks)]
            for g in set(route):
                ys = [labels[j] for j in addresses if route[j] == g]
                hits = sum(((a ^ b) & mask) == 0
                           for i, a in enumerate(ys) for j, b in enumerate(ys)
                           if i != j for mask in (3, 5, 9, 6, 10, 12))
                total += Fraction(hits, len(ys)-1)
        return total / (12*len(picks))

    def assignment(from_groups):
        changed = actual[:]
        for target, source in zip(groups, from_groups, strict=True):
            for i, j in zip(target, source, strict=True):
                changed[2*i:2*i+2] = actual[2*j:2*j+2]
        return changed

    values, rivals = [], set()
    for source in product(*(permutations(g) for g in groups)):
        labels = assignment(source)
        b, x = [direct(route, labels) for route in routes.values()]
        den, q = _stream(routes, labels, picks, groups, tuple(routes), 5489, 0)
        require(Fraction(q["D"][0], den) == b and Fraction(q["C"][0], den) == x,
                "pooled Q disagrees with distinct ordered pairs")
        values.append(x-b)
        rivals.add(b)
    tails = [sum(v >= observed for v in values) for observed in values]
    require(len(rivals) > 1 and len(values) == 24 and tails[0] == 7 and values.count(values[0]) == 2
            and all(sum(t <= k for t in tails) <= k for k in range(25)),
            "fixed recipient bits or conservative rank under ties")

    # mt19937_64(5489) starts with j=(1,0,0,0) and then (2,0,1,0)
    # at k=(3,2,2,2). Compare both fresh assignments, including the rival.
    require(_lib.d161_rejection_check() == 0, "rejection before modulo")
    den, q = _stream(routes, actual, picks, groups, tuple(routes), 5489, 2)
    for draw, source in enumerate(([[3, 0, 2], [1], [6, 4], [7, 5]],
                                   [[2, 0, 3], [1], [4, 6], [7, 5]]), start=1):
        labels = assignment(source)
        require(all(Fraction(q[name][draw], den) == direct(route, labels)
                    for name, route in routes.items()), "Fisher-Yates stream or reset")


def checks():
    """Only tiny synthetic examples. No private readers or fitted artifacts."""
    _enumerate()
    # C resolves a second bit within D. H refines C by an irrelevant bit and
    # has no residual signal. N0 has a pooled singleton in the fallback group.
    routes = {name: [] for name in RIVALS}
    actual, picks = [], []
    for i in range(32):
        d, c = i//8 % 2, i//4 % 4
        for name, g in (("D", d), ("C", c), ("H", 2*c+i%2), ("N0", 16 if i == 0 else 0)):
            routes[name].extend((g, g))
        actual.extend(([0, 7, 8, 15][c],)*2)
        picks.append(i % 2)
    ranks = test(routes, actual, picks, 16)
    require(len(ranks) == 8 and ranks["C_D"]["observed"][0] > 0 and ranks["C_D"]["e"] <= 49
            and ranks["C_D"]["mobility"]["varying_routes_and_labels_originals"] == 32
            and ranks["H_C"]["observed"] == [0, 1] and ranks["H_C"]["e"] == DRAWS
            and ranks["H_C"]["all_tied"] and ranks["H_C"]["mobility"]["varying_routes_originals"] == 32
            and ranks["H_C"]["mobility"]["varying_routes_and_labels_originals"] == 0
            and ranks["C_N0"]["e"] is None and ranks["N0_C"]["observed"] is None,
            "planted signal, null refinement or unavailable panel")
    # All rival strata singleton, yet the pooled half-groups each have size 4.
    rival = [0, 0, 0, 1, 1, 0, 1, 1]*2
    routes = {"D": rival, "C": [16]*16, "H": [1]*16, "N0": rival}
    actual, picks = list(range(16)), [0]*8
    fixed = test(routes, actual, picks, 4)["C_D"]
    require(fixed["all_tied"] and fixed["p"] == [8000, 8000]
            and fixed["mobility"]["singleton_strata"] == 8, "no-movement rank")
    for observed, expected in ((7951, 49), (7950, 50)):
        r = _rank([observed, *range(1, 8000)], [0]*8000, 8000)
        require(r["e"] == expected and r["ties"] == 1 and r["median"] == [1, 2]
                and r["upper"] == [159, 160] and (r["p"][0]*160 <= r["p"][1]) == (expected <= 49),
                "rank indexing, ties or exceedance boundary")
    # Given s, changing t changes the Bernoulli mean by 1/4. Nonetheless
    # conditioning on t alone retains less population Q than conditioning on s.
    def purity(a):
        return (Fraction(1, 2)+a)**2 + (Fraction(1, 2)-a)**2

    require(purity(Fraction(1, 4)) - purity(Fraction(1, 8)) == Fraction(3, 32),
            "incremental signal need not improve Q")
    for args in ((routes, actual, picks, 8), (routes, actual[:-1], picks, 4),
                 (routes, actual, [2]*8, 4), (routes, [16]*16, picks, 4),
                 ({**routes, "H": [17]*16}, actual, picks, 4)):
        try:
            _validate(*args)
        except ValueError:
            continue
        raise ValueError("invalid permutation inputs accepted")
