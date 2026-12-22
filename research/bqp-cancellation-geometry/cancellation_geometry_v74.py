"""Find a downward-closed set of gates with maximum per-wire return score."""
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from heapq import heappop, heappush
import json
import sys

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order

from bqp_experiment_v5 import normalize
from cancellation_geometry_v69 import Certificate
from cancellation_geometry_v71 import decide as observable
from cancellation_geometry_v72 import amplitude_mass, fallback as old_fallback
from cancellation_geometry_v73 import outgoing, projected_mass, score_changes


def dependency_order(gates):
    parents, followers, remaining = [], defaultdict(list), []
    last = {}
    ready = []
    for i, gate in enumerate(gates):
        prev = {last[q] for q in gate[1:] if q in last}
        parents.append(prev)
        remaining.append(len(prev))
        if not prev:
            heappush(ready, (gate, i))
        for parent in prev:
            followers[parent].append(i)
        for q in gate[1:]:
            last[q] = i
    order = []
    while ready:
        _, i = heappop(ready)
        order.append(i)
        for j in followers[i]:
            remaining[j] -= 1
            if not remaining[j]:
                heappush(ready, (gates[j], j))
    return parents, order


def cut_plan(gates):
    """Min-cut gives the smallest ideal attaining the maximum total score."""
    parents, order = dependency_order(gates)
    weights = score_changes(gates)[1:]
    source, sink = len(gates), len(gates)+1
    total = sum(max(0,w) for w in weights)
    if not total:
        return [], [gates[i] for i in order], 0
    arcs = []
    for i, (w, prev) in enumerate(zip(weights, parents)):
        if w > 0:
            arcs.append((source, i, w))
        if w < 0:
            arcs.append((i, sink, -w))
        arcs.extend((i, p, total+1) for p in prev)
    row, col, cap = zip(*arcs)
    graph = csr_matrix((cap,(row,col)),shape=(sink+1,sink+1),dtype='int64')
    # SciPy's flow implementation uses signed 32-bit arithmetic internally.
    if total+1 >= 2**31:
        raise OverflowError('flow capacity exceeds supported range')
    flow = maximum_flow(graph,source,sink)
    residual = graph - flow.flow
    residual.eliminate_zeros()
    reachable = set(breadth_first_order(residual,source,directed=True,return_predecessors=False))
    ideal = reachable - {source}
    assert sink not in ideal and all(parents[i] <= ideal for i in ideal)
    score = sum(weights[i] for i in ideal)
    assert score == total - flow.flow_value
    return ([gates[i] for i in order if i in ideal],
            [gates[i] for i in order if i not in ideal], score)


def interior(gates, output, initial):
    empty = Certificate('dependency cut inconclusive',Fraction(0),Fraction(1))
    try:
        prefix, suffix, _ = cut_plan(gates)
    except OverflowError:
        return empty
    if not prefix or not suffix:
        return empty
    q = outgoing(suffix,initial,output)
    if q is None:
        return empty
    m = amplitude_mass(prefix,initial,initial)
    if m is None:
        return empty
    name = 'dependency deterministic suffix' if q in (0,1) else 'dependency mixed suffix'
    return Certificate(name,projected_mass(m,q),1-projected_mass(m,1-q),cut=len(prefix))


def fallback(gates, output, initial):
    result = interior(gates,output,initial)
    if result.label != 'UNRESOLVED':
        return result
    other = old_fallback(gates,output,initial)
    return Certificate(other.method,max(result.lower,other.lower),min(result.upper,other.upper))


def decide(circuit, output=0, initial=0):
    gates = normalize(circuit,output,initial)
    return observable(gates,output,initial,fallback=fallback)


if __name__ == '__main__':
    p = json.load(sys.stdin)
    r = decide(p['gates'],p.get('output',0),p.get('initial',0))
    print(json.dumps(dict(label=r.label,**asdict(r)),default=str))
