"""Study 160. Fit-only T, T8 and their matched controls, with no photo I/O.

Only the outer caller knows the split manifest. Here ids are window IDs from
the three fitting folds. order is the saved tie order across all four folds.
Profiles are integer 16-vectors. Divide each by its sum before comparison.
"""
from collections import Counter, defaultdict
import ctypes as ct
from fractions import Fraction
from math import lcm
from pathlib import Path
from random import Random
from time import perf_counter_ns as clock

from distill158_deploy import require

K = 31
INNER = (8, 9, 13, 14, 17, 18, 22, 23)  # 158 visible_index after packing
MASK = sum(1 << bit for bit in INNER)
_lib = None


def load(path):
    global _lib
    lib = ct.CDLL(str(Path(path).resolve()))
    ptr, size = ct.c_void_p, ct.c_size_t
    lib.d160_neighbors.argtypes = [ptr, size, ptr, size, ptr, ptr, ptr, ptr]
    lib.d160_neighbors.restype = ct.c_int
    _lib = lib


def _nearest(bank, queries):
    n, m = len(bank), len(queries)
    donors = (ct.c_uint16 * (m*K))()
    tied = (ct.c_uint16 * m)()
    radius, taken = (ct.c_uint8 * m)(), (ct.c_uint8 * m)()
    status = _lib.d160_neighbors((ct.c_uint32 * n)(*bank), n,
                                 (ct.c_uint32 * m)(*queries), m,
                                 donors, tied, radius, taken)
    require(status == 0, "neighbor search failed or bank out of bounds")
    return donors, tied, radius, taken


def _address(word):
    return sum(((word >> bit) & 1) << i for i, bit in enumerate(INNER))


def _plan(words, addresses, actual, ids, folds, fold, order):
    require(len(words) == len(addresses) == len(actual) == len(ids) == len(folds),
            "unaligned fitting windows")
    require(all(type(v) is int and 0 <= v < 1 << bits
                for seq, bits in ((words, 32), (addresses, 8), (actual, 4), (folds, 2))
                for v in seq), "invalid fit value")
    require(all(_address(w) == u for w, u in zip(words, addresses)),
            "student signs disagree with wide view")
    require(type(fold) is int and fold in range(4)
            and set(folds) == set(range(4)) - {fold}, "wrong fitting folds")
    positions = {w: i for i, w in enumerate(ids)}
    require(all(type(w) is int and w >= 0 for seq in (ids, order) for w in seq)
            and len(positions) == len(ids) and len(set(order)) == len(order)
            and positions.keys() <= set(order), "missing or repeated window ID")
    require(all((w ^ 1) in positions and folds[positions[w ^ 1]] == folds[i]
                for i, w in enumerate(ids)), "missing or separated siblings")
    ordered = [positions[w] for w in order if w in positions]
    calls = []
    for f in sorted(set(folds)):
        q = [i for i, g in enumerate(folds) if g == f]
        bank = [i for i in ordered if folds[i] != f]
        require(len(q) + len(bank) == len(ids) and len(bank) >= K and
                not {ids[i] // 2 for i in q}.intersection(ids[i] // 2 for i in bank),
                "invalid donor bank or original overlap")
        calls.append((q, bank))
    return calls, positions


def _deciles(values):
    # Lower order statistics at 0, 10, ..., 100 percent.
    ordered = sorted(values)
    return [ordered[i*(len(ordered)-1)//10] for i in range(11)]


def _lists(features, addresses, calls, check_reuse):
    # Cache compact bank-local donor lists, then reduce to sufficient counts
    # keyed by (query pattern, donor window). Do not deduplicate repeated votes.
    start = clock()
    batches = [_nearest([features[j] for j in bank], [features[i] for i in q])
               for q, bank in calls]
    search_ns = clock() - start
    votes = defaultdict(Counter)
    available, selected_at_radius, radii = [], [], Counter()
    repeated = 0
    for (q, bank), (indices, tied, radius, taken) in zip(calls, batches, strict=True):
        first = {}
        for k, i in enumerate(q):
            u = addresses[i]
            selected = indices[K*k:K*(k+1)]
            if check_reuse:
                repeated += int(u in first)
                require(first.setdefault(u, selected) == selected,
                        "T8 changed its lists within query fold and pattern")
            votes[u].update(bank[j] for j in selected)
            require(1 <= taken[k] <= min(K, tied[k]), "invalid cutoff counts")
            available.append(tied[k])
            selected_at_radius.append(taken[k])
            radii[radius[k]] += 1
    diag = dict(cutoff_available_deciles=_deciles(available),
                cutoff_selected_deciles=_deciles(selected_at_radius),
                cutoff_available_total=sum(available), cutoff_selected_total=sum(selected_at_radius),
                cutoff_tied_queries=sum(a > 1 for a in available),
                cutoff_split_queries=sum(a > s for a, s in zip(available, selected_at_radius)),
                cutoff_radius_queries=sorted(radii.items()), search_ns=search_ns)
    if check_reuse:
        diag["identical_repeated_lists_checked"] = repeated
    return votes, diag


def _describe(votes, support, addresses, ids):
    # Histograms across patterns give one observation per supported pattern.
    # The Hamming histogram instead counts each vote, including repetitions.
    distance = [0]*9
    windows, originals, concentration = Counter(), Counter(), []
    for u, by_window in votes.items():
        by_original = Counter()
        for j, n in by_window.items():
            distance[(u ^ addresses[j]).bit_count()] += n
            by_original[ids[j] // 2] += n
        total = K * support[u]
        require(by_original.total() == total, "donor votes lost")
        windows[len(by_window)] += 1
        originals[len(by_original)] += 1
        concentration.append(Fraction(sum(w*w for w in by_original.values()), total*total))
    require(sum(distance) == K*len(ids) and len(concentration) == len(support),
            "incomplete donor distribution")
    return dict(votes=sum(distance), student_distance_votes=distance,
                distinct_windows_patterns=sorted(windows.items()),
                distinct_originals_patterns=sorted(originals.items()),
                original_concentration_deciles=[
                    [r.numerator, r.denominator] for r in _deciles(concentration)])


def _hist(votes, support, labels):
    rows = {}
    for u, weights in votes.items():
        row = [support[u]]*16  # one pseudocount per query, per bin
        for j, n in weights.items():
            row[labels[j]] += n
        require(sum(row) == 47*support[u], "invalid teacher mass")
        rows[u] = tuple(row)
    return rows


def _replacement(votes, support, actual, teacher, keys, strata, histograms):
    """A or A8. Express the weighted donor means over an exact common scale."""
    rows = {}
    for u, weights in votes.items():
        masses = Counter()
        for j, n in weights.items():
            masses[keys[j]] += n
        scale = lcm(*(len(strata[g]) for g in masses))
        row = [support[u]*scale]*16
        for g, n in masses.items():
            weight = n*(scale // len(strata[g]))
            for y, count in histograms[g].items():
                row[y] += weight*count
        require(sum(row) == 47*support[u]*scale, "donor replacement mass")
        # Independently accumulate the centered votes from individual labels,
        # including every zero-vote member of every selected donor stratum.
        residual = [0]*16
        for g, n in masses.items():
            mean = n*scale // len(strata[g])
            for j in strata[g]:
                residual[actual[j]] += weights[j]*scale - mean
        require(all(teacher[u][y]*scale - row[y] == residual[y] for y in range(16)),
                "teacher residual identity")
        rows[u] = tuple(row)
    return rows


def _tails(words, pairs, rng):
    changed = list(words)
    for group in pairs:
        bundles = [(words[i] & ~MASK, words[j] & ~MASK) for i, j in group]
        rng.shuffle(bundles)
        for (i, j), (left, right) in zip(group, bundles, strict=True):
            changed[i] = (words[i] & MASK) | left
            changed[j] = (words[j] & MASK) | right
        require(Counter((changed[i] & ~MASK, changed[j] & ~MASK) for i, j in group)
                == Counter((words[i] & ~MASK, words[j] & ~MASK) for i, j in group),
                "Z separated bundles or changed fold")
    require(all((a ^ b) & MASK == 0 for a, b in zip(words, changed)), "Z moved student signs")
    return changed


def _labels(actual, strata, rng):
    labels = list(actual)
    for g in sorted(strata):
        indices = strata[g]
        shuffled = [actual[j] for j in indices]
        rng.shuffle(shuffled)
        for i, y in zip(indices, shuffled, strict=True):
            labels[i] = y
        require(Counter(labels[i] for i in indices) == Counter(actual[i] for i in indices),
                "Y changed a stratum marginal")
    return labels


def profiles(words, addresses, actual, ids, folds, fold, order):
    """Build one rotation from scratch. Return profile tables and public aggregates."""
    start = clock()
    calls, pos = _plan(words, addresses, actual, ids, folds, fold, order)
    support = Counter(addresses)
    votes, wide = _lists(words, addresses, calls, False)
    rows = {"T": _hist(votes, support, actual)}
    t_ns = clock() - start
    rows["Traw"] = {u: tuple(x - support[u] for x in row) for u, row in rows["T"].items()}
    require(all(sum(row) == K*support[u] and min(row) >= 0
                for u, row in rows["Traw"].items()), "teacher affine counts")
    wide.update(_describe(votes, support, addresses, ids))
    lists = {"T": wide}

    # Sort by saved original *index*, never by shuffled split position.
    pairs = defaultdict(list)
    keys = [(f, u, w & 1) for f, u, w in zip(folds, addresses, ids, strict=True)]
    strata = defaultdict(list)
    for w in sorted(ids):
        i = pos[w]
        strata[keys[i]].append(i)
        if not (w & 1):
            pairs[folds[i]].append((i, pos[w+1]))
    bundles = [pairs[f] for f in sorted(pairs)]
    histograms = {g: Counter(actual[i] for i in group) for g, group in strata.items()}
    common = keys, strata, histograms
    rows["A"] = _replacement(votes, support, actual, rows["T"], *common)
    narrow, info = _lists(addresses, addresses, calls, True)
    rows["T8"] = _hist(narrow, support, actual)
    rows["A8"] = _replacement(narrow, support, actual, rows["T8"], *common)
    info.update(_describe(narrow, support, addresses, ids))
    lists["T8"] = info

    used = Counter()
    for weights in votes.values():
        used.update(weights)
    y_diag = {}
    for b in range(4):
        seed = 160000 + 1000*fold + b
        z, y = f"Z_{b}", f"Y_{b}"
        altered = _tails(words, bundles, Random(seed + 200))
        replacement, info = _lists(altered, addresses, calls, False)
        rows[z] = _hist(replacement, support, actual)
        info.update(_describe(replacement, support, addresses, ids))
        info["changed_bundles"] = sum((words[i], words[j]) != (altered[i], altered[j])
                                      for group in bundles for i, j in group)
        lists[z] = info
        labels = _labels(actual, strata, Random(seed + 300))
        rows[y] = _hist(votes, support, labels)
        changed = sum(n for j, n in used.items() if labels[j] != actual[j])
        y_diag[y] = dict(changed_votes=changed, total_votes=used.total())

    search_ns = sum(x["search_ns"] for x in lists.values())
    comparisons = len(lists)*sum(len(q)*len(bank) for q, bank in calls)
    max_bits = max(32, ((K*max(support.values()))**2).bit_length(),
                   max(sum(r).bit_length() for table in rows.values() for r in table.values()))
    return rows, dict(search_ns=search_ns, profile_ns=clock()-start-search_ns, T_ns=t_ns,
                      comparisons=comparisons, max_bits=max_bits, lists=lists, Y=y_diag,
                      strata=len(strata), singleton_strata=sum(len(v) == 1 for v in strata.values()))


def checks():
    """Artificial banks only. Compare to stable sorting and exhaustive relabeling."""
    from itertools import permutations

    rng = Random(160)
    for bank in ([0]*53, [0]*30 + [0xffffffff]*9, [rng.getrandbits(32) for _ in range(79)]):
        queries = [0, 0xffffffff, 0xa5a5a5a5]
        indices, tied, radius, taken = _nearest(bank, queries)
        for i, word in enumerate(queries):
            distances = [(word ^ w).bit_count() for w in bank]
            first = sorted(range(len(bank)), key=distances.__getitem__)[:K]
            d = distances[first[-1]]
            require(indices[K*i:K*(i+1)] == first and radius[i] == d
                    and tied[i] == distances.count(d)
                    and taken[i] == sum(distances[j] == d for j in first),
                    "stable Hamming order or cutoff")

    # Two slots receive all 31 votes, the third receives none. All three
    # contribute to the mean. Compare the normalized A row to all six Y rows.
    votes, support = {0: Counter({0: 20, 1: 11})}, {0: 1}
    labels = [2, 5, 9]
    t = _hist(votes, support, labels)
    a = _replacement(votes, support, labels, t, [0]*3, {0: [0, 1, 2]},
                     {0: Counter(labels)})[0]
    perms = [_hist(votes, support, p)[0] for p in permutations(labels)]
    require(all(Fraction(a[y], sum(a)) == Fraction(sum(row[y] for row in perms), 6*47)
                for y in range(16)), "expectation under repeated donor reuse")

    # Each bank has 24 windows of each address. T8 selects 24 at distance 0,
    # then the first 7 of 24 at distance 8. Input order differs from both the
    # saved tie order and the original-index order used for perturbations.
    order = list(range(96))
    rng.shuffle(order)
    ids = [w for w in order if w//24 != 1]
    rng.shuffle(ids)
    folds = [w//24 for w in ids]
    addresses = [0x5a if (w//2) & 1 else 0xa5 for w in ids]
    words = [(rng.getrandbits(32) & ~MASK) |
             sum(((u >> j) & 1) << bit for j, bit in enumerate(INNER)) for u in addresses]
    actual = [rng.randrange(16) for _ in ids]
    inputs = words, addresses, actual, ids, folds, 1, order
    before = [v[:] for v in (words, addresses, actual, ids, folds, order)]
    rows, info = profiles(*inputs)
    require(before == [words, addresses, actual, ids, folds, order], "mutated fit inputs")
    by_id = {w: i for i, w in enumerate(ids)}
    for name, features in (("T", words), ("T8", addresses)):
        expected = {u: [0]*16 for u in set(addresses)}
        for i, u in enumerate(addresses):
            eligible = [by_id[w] for w in order if w//24 not in (1, folds[i])]
            selected = sorted(eligible, key=lambda j: (features[i] ^ features[j]).bit_count())[:K]
            for y in range(16):
                expected[u][y] += 1
            for j in selected:
                expected[u][actual[j]] += 1
        require(rows[name] == {u: tuple(row) for u, row in expected.items()},
                "two-fold donor eligibility or tie order")
    narrow = info["lists"]["T8"]
    require(narrow["cutoff_available_deciles"] == [24]*11
            and narrow["cutoff_selected_deciles"] == [7]*11
            and narrow["cutoff_available_total"] == 24*len(ids)
            and narrow["cutoff_selected_total"] == 7*len(ids)
            and narrow["cutoff_split_queries"] == narrow["cutoff_tied_queries"] == len(ids)
            and narrow["student_distance_votes"] == [24*len(ids)] + [0]*7 + [7*len(ids)]
            and narrow["identical_repeated_lists_checked"] == len(ids)-6,
            "T8 ties or repeated donors")
    require(all(x["changed_votes"] > 0 for x in info["Y"].values())
            and all(info["lists"][f"Z_{i}"]["changed_bundles"] > 0 for i in range(4)),
            "ineffective artificial perturbations")
    constant, diag = profiles(words, addresses, [6]*len(ids), ids, folds, 1, order)
    require(all((row[6]*47 == 32*sum(row) if name != "Traw" else row[6] == sum(row))
                for name, table in constant.items() for row in table.values())
            and all(x["changed_votes"] == 0 for x in diag["Y"].values()),
            "constant teacher or perturbation")
    for index, bad in ((1, [0]*len(ids)), (4, [1]*len(ids)), (6, order + [ids[0]])):
        invalid = list(inputs)
        invalid[index] = bad
        try:
            _plan(*invalid)
        except ValueError:
            continue
        raise ValueError("invalid training plan accepted")
