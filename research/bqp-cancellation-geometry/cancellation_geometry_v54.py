"""Round 54. Decide on one local split by comparing certified plan ceilings.

Run OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v54.py.
The four seed offsets, strict acceptance rule and three timing repeats are fixed.
"""
import json
from statistics import median
from time import perf_counter

from cancellation_geometry_v53 import (
    ENTRY_BUDGET, RECIPES, REPEATS, compact, contract, core, hyperplane,
    make_plan, parent_case, quadratic_gap, recover, reference, select_bit,
)

OFFSETS = (540000, 541000, 542000, 543000)
ROUTES = ('unsplit', 'always', 'guarded')


def plan_children(f, v, candidates):
    bit, _ = select_bit(f, candidates)
    jobs = []
    scalar = 0
    for h, w in hyperplane(f, v, bit):
        h, w, scale = core(h, w)
        if scale and any(t.bit_count() == 3 for t in h):
            jobs.append((scale, h, make_plan(h, w, 8)))
        elif scale:
            scalar += scale * quadratic_gap(h, w)
    return bit, jobs, scalar


def measure(route, f, v, candidates, parent):
    start = perf_counter()
    split = False
    proposal_bound = None
    proposal_seconds = 0.0
    bit_index = None
    if route != 'unsplit':
        bit, jobs, scalar = plan_children(f, v, candidates)
        bit_index = bit.bit_length() - 1
        proposal_bound = sum(plan.entries for _, _, plan in jobs)
        split = route == 'always' or proposal_bound < parent.entries
        proposal_seconds = perf_counter() - start
    if not split:
        jobs = [(1, f, parent)]
        scalar = 0
    bound = proposal_bound if split else parent.entries
    log = dict(split=split, bit=bit_index, proposal_bound=proposal_bound,
               bound=bound, proposal_seconds=proposal_seconds)
    if bound > ENTRY_BUDGET:
        return dict(**log, status='over budget'), None
    entries = 0
    for scale, phase, plan in jobs:
        value, _, work = contract(phase, plan)
        scalar += scale * value
        entries += work
    elapsed = perf_counter() - start
    assert entries <= bound
    return dict(**log, status='verified', entries=entries, seconds=elapsed), scalar


def run_case(recipe, offset):
    n, depth, seed, extended = recipe
    seed += offset
    start = perf_counter()
    gates, out, f, v, weight = parent_case(n, depth, seed, extended)
    log = dict(seed=seed, offset=offset, bits=v.bit_count())
    if not weight or not any(m.bit_count() == 3 for m in f):
        gap = quadratic_gap(f,v) if weight else 0
        p = (1 - weight*gap)/2
        elapsed = perf_counter()-start
        assert p == reference(gates, out)[0]
        return dict(**log, status='solved before selection', common_seconds=elapsed,
                    probability=str(p))
    f, parent, info = recover(compact(f, v), v.bit_count())
    sizes = info['block_sizes']
    i = sizes.index(max(sizes))
    candidates = ((1 << sizes[i])-1) << sum(sizes[:i])
    v = (1 << v.bit_count())-1
    common_seconds = perf_counter()-start
    truth = reference(gates, out)[0]
    records = {route: [] for route in ROUTES}
    for rep in range(REPEATS):
        for route in ROUTES[rep:] + ROUTES[:rep]:
            record, value = measure(route, f, v, candidates, parent)
            if value is not None:
                assert (1-weight*value)/2 == truth, (seed, route)
            records[route].append(record)
    summaries = {}
    for route, runs in records.items():
        summary = runs[0].copy()
        for key in ('seconds', 'proposal_seconds'):
            if key in summary:
                summary[key] = median(r[key] for r in runs)
        for key in ('split', 'bit', 'bound', 'proposal_bound', 'status', 'entries'):
            assert all(r.get(key) == summary.get(key) for r in runs)
        summaries[route] = summary
    guard = summaries['guarded']
    assert guard['bound'] == min(parent.entries, summaries['always']['bound'])
    witness = summaries['always' if guard['split'] else 'unsplit']
    assert guard.get('entries') == witness.get('entries')
    return dict(**log, status='tested', common_seconds=common_seconds,
                probability=str(truth), blocks=sizes, routes=summaries)


if __name__ == '__main__':
    for offset in OFFSETS:
        for recipe in RECIPES:
            print(json.dumps(run_case(recipe, offset)), flush=True)
