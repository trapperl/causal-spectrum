"""Round 53. Frozen, local bit selector on three fresh panels of five circuits.

Run with OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v53.py.
Each timing repeat starts from the same recovered phase and parent plan.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import json
from random import Random
from statistics import median
from time import perf_counter

from bqp_experiment_v5 import bitlist, random_circuit, reference
from cancellation_geometry_v13 import ordered_tree
from cancellation_geometry_v15 import search
from cancellation_geometry_v16 import checkpoint, quadratic_gap
from cancellation_geometry_v17 import compact
from cancellation_geometry_v22 import hyperplane
from cancellation_geometry_v28_cases import RECIPES
from cancellation_geometry_v50 import contract, core, make_plan
from cancellation_geometry_v51 import recover


OFFSETS = (530000, 531000, 532000)
REPEATS = 3
ENTRY_BUDGET = 20000000


def select_bit(phase, candidates):
    # Each neighbor y loses its last cubic term iff its total incidence
    # equals the number of cubic terms containing both x and y.
    degree = Counter()
    overlap = defaultdict(Counter)
    cancellations = Counter()
    for term in phase:
        if term.bit_count() == 3:
            group = tuple(bitlist(term))
            degree.update(group)
            for x in group:
                overlap[x].update(y for y in group if y != x)
                cancellations[x] += (term ^ x) in phase

    def score(x):
        freed = sum(count == degree[y] for y, count in overlap[x].items())
        return freed, cancellations[x], degree[x], -x

    chosen = max(bitlist(candidates), key=score)
    return chosen, score(chosen)[:3]


def parent_case(n, depth, seed, extended):
    gates = [('H', i) for i in range(n)] + random_circuit(n, depth, Random(seed))
    if extended:
        gates += [('H', n), ('H', n+1), ('CCX', n, n+1, n+2), ('CCX', 0, n+2, n+3)]
        out = n+3
    else:
        gates.append(('CCX', 3, n-2, n))
        out = n
    f, v, den = checkpoint(gates, out)
    order = list(bitlist(v))
    root, _ = ordered_tree(f, order)
    f, v, exp, *_ = search(f, v, order, steps=2, initial=root)
    f, v, scale = core(f, v)
    return gates, out, f, v, Fraction(2)**exp * scale / den


def evaluate(f, v, parent_plan, candidates, route):
    start = perf_counter()
    choice = {}
    if route == 'unsplit':
        jobs = [(1, f, parent_plan)]
        scalar = 0
    else:
        if route == 'local':
            bit, score = select_bit(f, candidates)
            choice['score'] = score
        else:
            bit = candidates & -candidates
        choice.update(bit=bit.bit_length()-1, select_seconds=perf_counter()-start)
        jobs = []
        scalar = 0
        for h, w in hyperplane(f, v, bit):
            h, w, scale = core(h, w)
            if scale and any(t.bit_count() == 3 for t in h):
                jobs.append((scale, h, make_plan(h, w, 8)))
            elif scale:
                scalar += scale * quadratic_gap(h, w)
    bound = sum(plan.entries for _, _, plan in jobs)
    if bound > ENTRY_BUDGET:
        return dict(**choice, bound=bound, status='budget'), None
    work = 0
    for scale, phase, plan in jobs:
        value, _, entries = contract(phase, plan)
        scalar += scale * value
        work += entries
    return dict(**choice, bound=bound, entries=work, seconds=perf_counter()-start), scalar


def run_case(recipe, offset):
    n, depth, original_seed, extended = recipe
    seed = original_seed + offset
    start = perf_counter()
    gates, out, f, v, multiplier = parent_case(n, depth, seed, extended)
    row = dict(seed=seed, offset=offset, bits=v.bit_count())
    if not multiplier or not any(t.bit_count() == 3 for t in f):
        p = (1 - (multiplier * quadratic_gap(f, v) if multiplier else 0))/2
        assert p == reference(gates, out)[0]
        return dict(**row, status='solved before selection', probability=str(Fraction(p)))
    f, parent_plan, info = recover(compact(f, v), v.bit_count())
    common_seconds = perf_counter()-start
    v = (1 << v.bit_count())-1
    sizes = info['block_sizes']
    i = sizes.index(max(sizes))
    candidates = ((1 << sizes[i])-1) << sum(sizes[:i])
    routes = ('unsplit', 'fixed', 'local')
    logs = defaultdict(list)
    truth = reference(gates, out)[0]
    for rep in range(REPEATS):
        for route in routes[rep:] + routes[:rep]:
            record, gap = evaluate(f, v, parent_plan, candidates, route)
            if gap is not None:
                assert (1 - multiplier * gap)/2 == truth, (seed, route)
            logs[route].append(record)
    for route, runs in list(logs.items()):
        summary = runs[0].copy()
        for key in ('seconds','select_seconds'):
            if key in summary:
                summary[key] = median(r[key] for r in runs)
        assert all(r['bound'] == summary['bound'] and r.get('entries') == summary.get('entries')
                   for r in runs)
        logs[route] = summary
    return dict(**row, status='tested', blocks=sizes, common_seconds=common_seconds,
                probability=str(truth), routes=logs)


def checks():
    # Cross-check the incidence score against actual removal of each variable.
    rng = Random(53)
    for n in range(3,9):
        for _ in range(8):
            v = (1 << n)-1
            f = {m for m in range(1 << n) if m.bit_count() in (2,3) and rng.random()<.25}
            cubics = [t for t in f if t.bit_count()==3]
            def brute_score(x):
                freed = sum(any(m & y for m in cubics) and
                            not any(m & y for m in cubics if not m & x)
                            for y in bitlist(v ^ x))
                terms = [m for m in cubics if m & x]
                return freed, sum((m ^ x) in f for m in terms), len(terms), -x
            best = max(bitlist(v), key=brute_score)
            assert select_bit(f, v) == (best, brute_score(best)[:3])


if __name__ == '__main__':
    checks()
    for offset in OFFSETS:
        for recipe in RECIPES:
            print(json.dumps(run_case(recipe, offset)), flush=True)
