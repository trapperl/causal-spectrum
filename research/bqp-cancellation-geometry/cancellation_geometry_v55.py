"""Round 55. Repeated guarded splits across an input-size ladder.

Run OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v55.py.
A depth cap counts accepted splits along each path. Every attempted split is timed.
"""
from collections import Counter
from dataclasses import dataclass
import json
from statistics import median
from time import perf_counter

from cancellation_geometry_v54 import (
    ENTRY_BUDGET, compact, contract, parent_case, plan_children, quadratic_gap,
    recover, reference,
)

SIZES = (8, 10, 12, 14)
DEPTHS = (0, 1, 2, 3)
REPLICATES = 5
TIMING_REPEATS = 3


@dataclass
class Node:
    phase: object
    live: int
    plan: object
    weight: int
    candidates: int


def prepare(root, limit):
    frontier = [(0, root)]
    leaves = []
    scalar = 0
    attempts, accepted = Counter(), Counter()
    while frontier:
        level, node = frontier.pop()
        if level < limit:
            attempts[level] += 1
            _, children, constant = plan_children(node.phase, node.live, node.candidates)
            if sum(plan.entries for _, _, plan in children) < node.plan.entries:
                accepted[level] += 1
                scalar += node.weight * constant
                for scale, h, plan in children:
                    live = plan.cut | sum(plan.order)
                    frontier.append((level+1, Node(h, live, plan, node.weight*scale, live)))
                continue
        leaves.append(node)
    return (leaves, scalar, [attempts[i] for i in range(limit)],
            [accepted[i] for i in range(limit)])


def measure(root, limit):
    start = perf_counter()
    leaves, gap, attempts, accepted = prepare(root, limit)
    bound = sum(node.plan.entries for node in leaves)
    planning_seconds = perf_counter()-start
    log = dict(bound=bound, attempts=attempts, accepted=accepted,
               planned_contractions=sum(node.plan.leaves for node in leaves),
               planning_seconds=planning_seconds)
    if bound > ENTRY_BUDGET:
        return dict(**log, status='over budget'), None
    entries = 0
    for node in leaves:
        value, _, work = contract(node.phase, node.plan)
        entries += work
        gap += node.weight * value
    elapsed = perf_counter()-start
    assert entries <= bound
    return dict(**log, status='verified', entries=entries, seconds=elapsed), gap


def run_case(n, rep):
    seed = 550000+100*n+rep
    start = perf_counter()
    gates, out, f, v, weight = parent_case(n, 11*n, seed, True)
    log = dict(seed=seed, data_wires=n, random_gates=11*n, residual_bits=v.bit_count())
    if not weight or not any(m.bit_count()==3 for m in f):
        p = (1-weight*(quadratic_gap(f,v) if weight else 0))/2
        common = perf_counter()-start
        assert p == reference(gates, out)[0]
        return dict(**log, status='solved before selection', common_seconds=common,
                    probability=str(p))
    f, plan, info = recover(compact(f,v), v.bit_count())
    v = (1 << v.bit_count())-1
    sizes = info['block_sizes']
    first = sizes.index(max(sizes))
    candidates = ((1 << sizes[first])-1) << sum(sizes[:first])
    root = Node(f,v,plan,1,candidates)
    common = perf_counter()-start
    truth = reference(gates, out)[0]
    runs = {d: [] for d in DEPTHS}
    for repeat in range(TIMING_REPEATS):
        shift = (rep + repeat) % len(DEPTHS)
        for d in DEPTHS[shift:]+DEPTHS[:shift]:
            result, value = measure(root,d)
            if value is not None:
                assert (1-weight*value)/2 == truth, (seed,d)
            runs[d].append(result)
    routes = {}
    for d, records in runs.items():
        summary = records[0].copy()
        for key in summary:
            if key in ('seconds','planning_seconds'):
                summary[key] = median(r[key] for r in records)
            else:
                assert all(r[key] == summary[key] for r in records)
        routes[d] = summary
        if d:
            assert summary['bound'] <= routes[d-1]['bound']
            assert summary['accepted'][:-1] == routes[d-1]['accepted']
    return dict(**log, status='tested', probability=str(truth), common_seconds=common,
                routes=routes)


if __name__ == '__main__':
    for size in SIZES:
        for case in range(REPLICATES):
            print(json.dumps(run_case(size, case)), flush=True)
