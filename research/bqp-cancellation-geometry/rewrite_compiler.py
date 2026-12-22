"""Rewrite Hadamards using Boolean functions of path bits, then count signs.

The combined entry point keeps the nested compiler's exact summaries when
available. compile_paths() runs the new pass alone on an ordinary gate list.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F

from bqp_experiment_v5 import cone, normalize
from function_compiler import Predicates, Unsupported, compile_circuit as nested
from projection_influence import extract


def _toggle(terms, p):
    if p:
        if p in terms:
            terms.remove(p)
        else:
            terms.add(p)


def _by_next_use(stream):
    """Permute each contiguous H run by first subsequent use of its wires."""
    result = list(stream)
    next_use = {}
    i = len(stream)-1
    while i >= 0:
        g = stream[i]
        if g[0] != 'H':
            for q in (g[1:2] if g[0] == 'TEST' else g[1:]):
                next_use[q] = i
            i -= 1
            continue
        end = i+1
        while i >= 0 and stream[i][0] == 'H':
            i -= 1
        result[i+1:end] = sorted(stream[i+1:end],
                                 key=lambda h: next_use.get(h[1], len(stream)))
        for j in range(end-1, i, -1):
            next_use[result[j][1]] = j
    return result


def _declare(gates, output, dd, masks, reorder):
    """Two paths in temporal order, with their final wire values equated."""
    read = extract(gates, output) if masks else None
    masked = read is not None and len({g[2] for g in read[0] if g[0] == 'TEST'}) <= 1
    if masked:
        stream, flip, _ = read
        end = max((i+1 for i, g in enumerate(stream) if g[0] == 'TEST'), default=0)
        stream = stream[:end]
    else:
        stream, flip = cone(gates, output), 0
    if reorder:
        stream = _by_next_use(stream)
    paths = [{}, {}]
    checks, signs = set(), set()
    _toggle(signs, flip)
    count = 0
    for op, *args in stream:
        if op == 'TEST':
            checks.add(paths[0].get(args[0], 0))
            continue
        t = args[-1]
        for wire in paths:
            old = wire.get(t, 0)
            if op == 'H':
                fresh = dd.node(count, 0, 1)
                count += 1
                _toggle(signs, dd.combine('&', old, fresh))
                wire[t] = fresh
            else:
                control = 1
                for q in args[:-1]:
                    control = dd.combine('&', control, wire.get(q, 0))
                wire[t] = dd.combine('^', old, control)
    if not masked:
        _toggle(signs, paths[0].get(output, 0))
    for q, p in paths[0].items():
        checks.add(dd.combine('^', p, paths[1][q]))
    checks.discard(0)
    return count, checks, signs, masked


def _reduce(dd, count, checks, signs):
    """Each removed bit is forced, summed by interference, or free."""
    live = set(range(count))
    stats = Counter()
    support = dd.support
    required = {}

    def xor(a, b):
        return dd.combine('^', a, b)

    def on_all_pass_paths(p):
        # A path to zero that skips x permits both x values. Such an x
        # cannot be forced by this check. Intersect only passing branches.
        if p == 0:
            return frozenset()
        if p not in required:
            q, lo, hi = dd.nodes[p]
            must = [on_all_pass_paths(t) for t in (lo, hi) if t != 1]
            required[p] = frozenset.intersection(*must) | {q}
        return required[p]

    def split(p, x):
        return dd.bind((p,), {x: 0})[0], dd.bind((p,), {x: 1})[0]

    def pivot():
        for p in sorted(checks, key=lambda r: (len(support[r]), r)):
            for x in sorted(on_all_pass_paths(p), reverse=True):
                lo, hi = split(p, x)
                # A check must equal zero. If both branches reject, leaving
                # the substituted check in place still rejects this input.
                if dd.combine('&', xor(1, lo), xor(1, hi)) == 0:
                    return x, lo
        return None

    while live and 1 not in checks:
        forced = pivot()
        if forced is not None:
            x, value = forced

            def replace(p):
                if x not in support[p]:
                    return p
                a, b = split(p, x)
                return xor(a, dd.combine('&', value, xor(a, b)))

            checks = {replace(p) for p in sorted(checks)} - {0}
            updated = set()
            for p in sorted(signs):
                _toggle(updated, replace(p))
            signs = updated
            stats['forced'] += 1
        else:
            constrained = set().union(*(support[p] for p in checks))
            candidates = live-constrained
            if not candidates:
                break
            degree = Counter(q for p in signs for q in support[p])
            x = min(candidates, key=lambda q: (degree[q], q))
            derivative = 0
            updated = set()
            for p in sorted(signs):
                if x in support[p]:
                    a, b = split(p, x)
                    derivative = xor(derivative, xor(a, b))
                    _toggle(updated, a)
                else:
                    _toggle(updated, p)
            if derivative:
                checks.add(derivative)
            signs = updated
            stats['interference' if derivative else 'free'] += 1
        live.remove(x)
    return tuple(sorted(live)), checks, signs, stats


@dataclass(frozen=True)
class PathProgram:
    """Two reduced Boolean outputs. Evaluate their signed count on demand."""
    masked: bool
    path_bits: int
    forced: int
    interference: int
    free: int
    remaining: int
    allocated: int
    # Table entries are (level, low, high). Terminals 0 and 1 have no row.
    table: tuple
    positive: int
    negative: int

    def sign(self):
        # Children were allocated before parents. Account for skipped bits.
        levels = [self.remaining, self.remaining]
        totals = [0, 1]
        for level, lo, hi in self.table:
            levels.append(level)
            totals.append(sum(totals[j] << (levels[j]-level-1) for j in (lo, hi)))
        def count(root):
            return totals[root] << levels[root]
        gap = count(self.positive)-count(self.negative)
        return F(gap << (self.free+self.interference), 1 << (self.path_bits//2))


def _finish(dd, masked, count, live, checks, signs, stats):
    valid, phase = 1, 0
    for p in sorted(checks):
        valid = dd.combine('&', valid, dd.combine('^', 1, p))
        if valid == 0:
            break
    if valid:
        for p in sorted(signs):
            phase = dd.combine('^', phase, p)
    negative = dd.combine('&', valid, phase)
    positive = dd.combine('^', valid, negative)
    # Discard intermediate declarations, retaining both final roots together.
    used, pending = set(), [positive, negative]
    while pending:
        p = pending.pop()
        if p >= 2 and p not in used:
            used.add(p)
            pending.extend(dd.nodes[p][1:])
    level = {x: i for i, x in enumerate(live)}
    ids = {0: 0, 1: 1}
    table = []
    for p in sorted(used):
        x, lo, hi = dd.nodes[p]
        ids[p] = len(ids)
        table.append((level[x], ids[lo], ids[hi]))
    return PathProgram(masked, count, stats['forced'], stats['interference'],
                       stats['free'], len(live), len(dd.nodes), tuple(table),
                       ids[positive], ids[negative])


def compile_paths(circuit, output=0, *, nodes=100000, masks=True, reduce=True, reorder=True):
    """Compile without assuming that any classical permutation is restored."""
    gates = normalize(circuit, output, 0)
    dd = Predicates(nodes)
    try:
        count, checks, signs, masked = _declare(gates, output, dd, masks, reorder)
        if reduce:
            live, checks, signs, stats = _reduce(dd, count, checks, signs)
        else:
            live, stats = tuple(range(count)), Counter()
        return _finish(dd, masked, count, live, checks, signs, stats)
    except RecursionError as exc:
        raise Unsupported('predicate recursion depth') from exc


def compile_circuit(circuit, output=0, *, nodes=100000, **nested_limits):
    """Try the original nested transfer compiler, then the Boolean rewrite."""
    gates = normalize(circuit, output, 0)
    try:
        return nested(gates, output, nodes=nodes, **nested_limits)
    except Unsupported:
        return compile_paths(gates, output, nodes=nodes)


def solve(circuit, output=0, **limits):
    try:
        program = compile_circuit(circuit, output, **limits)
    except Unsupported as exc:
        return dict(label='UNRESOLVED', reason=str(exc))
    p = (1-program.sign())/2
    assert 0 <= p <= 1
    label = 'YES' if p >= F(2, 3) else 'NO' if p <= F(1, 3) else 'GAP'
    return dict(label=label, probability=p, program=program)
