"""Feed retiring classical wire values into a decision diagram compiled from the suffix."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from bqp_experiment_v5 import BudgetExceeded, Diagram, normalize
from cancellation_geometry_v69 import Certificate


def boolean_apply(diagram, op, a, b, cap):
    """Memoized, nonrecursive Shannon expansion on the old diagram's Boolean edges."""
    def pair(x, y):
        return (x, y) if x <= y else (y, x)

    root = pair(a, b)
    stack = [(root, None)]
    cache = {}
    while stack:
        key, children = stack.pop()
        if key in cache:
            continue
        x, y = key
        if children is not None:
            q, low, high = children
            result = diagram.mk(q, cache[low], cache[high])
        elif x == diagram.zero or x == y:
            if op == 'and':
                result = x
            else:
                result = y if x == diagram.zero else diagram.zero
        elif op == 'and' and x == diagram.one:
            result = y
        else:
            q = min(diagram.top(x), diagram.top(y))
            x0, x1 = diagram.split(x, q)
            y0, y1 = diagram.split(y, q)
            low, high = pair(x0, y0), pair(x1, y1)
            stack.extend(((key, (q, low, high)), (high, None), (low, None)))
            continue
        if len(cache) >= cap:
            raise BudgetExceeded('Boolean gate operation exceeds budget')
        cache[key] = result
    return cache[root]


def first_return(gates, seeds, start):
    """Skip a permutation of the fair register. Split where a seed returns in a later run."""
    while start < len(gates) and all(q in seeds for q in gates[start][1:]):
        start += 1
    last = {}
    for i in range(start, len(gates)):
        for q in gates[i][1:]:
            if q in seeds:
                if q in last and last[q] < i-1:
                    return start, i
                last[q] = i
    return None


def readout_cone(suffix, output):
    live = {output}
    backwards = []
    for gate in reversed(suffix):
        if gate[-1] in live:
            backwards.append(gate)
            live.update(gate[1:-1])
    return backwards[::-1], live


def compile_readout(suffix, output, order, ones, cap):
    diagram = Diagram(len(order), 2+len(order)+2*len(suffix)*cap)
    wires = {q:diagram.mk(j, diagram.zero, diagram.one) for j, q in enumerate(order)}
    wires.update((q, diagram.one) for q in ones)
    for name, *qs in suffix:
        if name == 'X':
            change = diagram.one
        elif name == 'CX':
            change = wires.get(qs[0], diagram.zero)
        else:
            change = boolean_apply(diagram, 'and', wires.get(qs[0], diagram.zero),
                                   wires.get(qs[1], diagram.zero), cap)
        wires[qs[-1]] = boolean_apply(diagram, 'xor', wires.get(qs[-1], diagram.zero), change, cap)
    return diagram, wires.get(output, diagram.zero)


@dataclass
class Result:
    certificate: Certificate
    cut: int
    peak_rows: int
    diagram_nodes: int


def _evaluate_cut(gates, seeds, start, cut, output, budget):
    """The register at start must be uniform on seeds and zero elsewhere."""
    prefix = gates[start:cut]
    suffix, relevant = readout_cone(gates[cut:], output)
    first, last = {}, {}
    unknown, ones = set(seeds), set()
    for i, gate in enumerate(prefix):
        for q in gate[1:]:
            first.setdefault(q, i)
            last[q] = i
        target = gate[-1]
        controls = gate[1:-1]
        if all(q in ones for q in controls):
            if target not in unknown:
                ones.symmetric_difference_update((target,))
        elif all(q in ones or q in unknown for q in controls):
            unknown.add(target)
            ones.discard(target)
    # Untouched non-seeds are known zero. Untouched seeds remain independently fair.
    order = sorted(relevant & unknown, key=lambda q:(last.get(q, len(prefix)), q))
    index = {q:j for j, q in enumerate(order)}
    cap = max(budget, 4*(len(gates)+1))
    diagram, root = compile_readout(suffix, output, order, ones & relevant, cap)
    sites = sorted(first)
    axis = {q:1 << j for j, q in enumerate(sites)}
    counts = {(0, root):1}
    peak = 1

    def step(edge, q, bit):
        # Edges can skip irrelevant inputs.
        pos = diagram.top(edge)
        if pos < index[q]:
            raise AssertionError('unprocessed suffix variable')
        return diagram.split(edge, index[q])[bit] if pos == index[q] else edge

    for i, (_, *qs) in enumerate(prefix):
        fresh = [axis[q] for q in qs if q in seeds and first[q] == i]
        size = len(counts) << len(fresh)
        if size > budget:
            raise BudgetExceeded('joint first-pass and suffix states exceed budget')
        peak = max(peak, size)
        retire = sorted(q for q in qs if last[q] == i)
        forget = sum(axis[q] for q in retire)
        taps = [q for q in retire if q in index]
        controls = sum(axis[q] for q in qs[:-1])
        target = axis[qs[-1]]
        following = Counter()
        for bits in product(*[(0, b) for b in fresh]):
            new_bits = sum(bits)
            for (state, edge), weight in counts.items():
                value = state | new_bits
                if value & controls == controls:
                    value ^= target
                for q in taps:
                    edge = step(edge, q, int(bool(value & axis[q])))
                following[value & ~forget, edge] += weight
        counts = following

    # All remaining diagram variables are untouched fair inputs. Average a node once.
    # Child IDs are always smaller than their parent's ID in Diagram.mk.
    means = [Fraction(1)]
    for _, a, b in diagram.nodes[1:]:
        means.append((a[0]*means[a[1]] + b[0]*means[b[1]])/2)
    mass = sum(counts.values())
    p = sum(w*edge[0]*means[edge[1]] for (state, edge), w in counts.items())/mass
    cert = Certificate('nonlinear readout at first-pass retirement', p, p, cut)
    return Result(cert, cut, peak, len(diagram.nodes)-1)


def analyze(circuit, output, budget):
    if type(budget) is not int or budget < 1:
        raise ValueError('require a positive integer budget')
    gates = normalize(circuit, output, 0)
    seeds = set()
    start = 0
    while start < len(gates) and gates[start][0] == 'H':
        q = gates[start][1]
        if q in seeds:
            return None
        seeds.add(q)
        start += 1
    if not seeds or any(g[0] == 'H' for g in gates[start:]):
        return None
    location = first_return(gates, seeds, start)
    if location is None:
        return None
    try:
        return _evaluate_cut(gates, seeds, *location, output, budget)
    except BudgetExceeded:
        return None
