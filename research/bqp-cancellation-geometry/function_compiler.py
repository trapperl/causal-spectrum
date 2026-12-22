"""Infer and compile nested, read-only controls from native private-mask gates.

The input is an ordinary list of H/X/CX/CCX gates on an all-zero input.
No register boundaries, activity predicates or transfer matrices are supplied.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import groupby

from projection_influence import extract


class Unsupported(Exception):
    """The current compiler could not certify the required structure."""


class Predicates:
    """Reduced ordered Boolean diagrams. Handles 0 and 1 are constants."""
    def __init__(self, cap):
        self.cap = cap
        self.nodes = [None, None]
        self.unique = {}
        self.memo = {}
        self.support = [frozenset(), frozenset()]

    def node(self, q, lo, hi):
        if lo == hi:
            return lo
        key = q, lo, hi
        if key not in self.unique:
            if len(self.nodes) >= self.cap:
                raise Unsupported('predicate node cap')
            self.unique[key] = len(self.nodes)
            self.nodes.append(key)
            self.support.append(self.support[lo] | self.support[hi] | {q})
        return self.unique[key]

    def combine(self, op, a, b):
        if a > b:
            a, b = b, a
        if op == '&':
            if a == 0 or a == b:
                return a
            if a == 1:
                return b
        else:
            if a == b:
                return 0
            if a == 0:
                return b
        key = op, a, b
        if key not in self.memo:
            q, u, v = self.nodes[b]
            if a >= 2:
                q = min(q, self.nodes[a][0])
            if self.nodes[b][0] != q:
                u = v = b
            x, y = self.nodes[a][1:] if a >= 2 and self.nodes[a][0] == q else (a, a)
            self.memo[key] = self.node(q, self.combine(op, x, u), self.combine(op, y, v))
        return self.memo[key]

    def bind(self, roots, assignment):
        memo = {0: 0, 1: 1}

        def visit(p):
            if p not in memo:
                q, lo, hi = self.nodes[p]
                if q in assignment:
                    memo[p] = visit(hi if assignment[q] else lo)
                else:
                    memo[p] = self.node(q, visit(lo), visit(hi))
            return memo[p]
        return tuple(map(visit, roots))

    def bits(self, p, positions):
        mask = []
        for x in range(1 << len(positions)):
            t = p
            while t >= 2:
                q, lo, hi = self.nodes[t]
                t = hi if x >> positions[q] & 1 else lo
            mask.append(t)
        return tuple(mask)


@dataclass(frozen=True)
class Test:
    wires: frozenset
    frame: tuple
    reject: int


def _read(circuit, output, dd):
    parsed = extract(circuit, output)
    if parsed is None:
        raise Unsupported('private masks required')
    stream, flip, _ = parsed
    if len({g[2] for g in stream if g[0] == 'TEST'}) > 1:
        raise Unsupported('multiple accumulators')
    # Accumulated data gates before each test, with adjacent inverses removed.
    stack, frames = [], []
    for g in stream:
        if g[0] == 'TEST':
            frames.append((tuple(stack), g[1]))
        elif stack and stack[-1] == g:
            stack.pop()
        else:
            stack.append(g)
    # An optional common |-> preparation turns later controlled X into phase.
    minus = None
    if frames and len(frames[0][0]) >= 2:
        first, second = frames[0][0][:2]
        if (first[0] == 'X' and second == ('H', first[1])
                and all(f[:2] == (first, second) for f, _ in frames)
                and all(t != first[1] and all(first[1] not in g[1:-1]
                         and g != second for g in f[2:]) for f, t in frames)):
            minus = first[1]
            frames = [(f[2:], t) for f, t in frames]
    data = {g[1] for f, _ in frames for g in f if g[0] == 'H'}
    inputs = {q: dd.node(q, 0, 1) for q in data}
    cache = {}
    tests = []
    for f, target in frames:
        if (f, target) not in cache:
            # Between H gates evaluate classical permutations symbolically.
            # A final permutation need not clean up. Its inverse follows
            # the diagonal test, leaving just the pulled-back predicate.
            changed, ops = {}, []
            for op, *controls, t in f:
                if op == 'H':
                    if changed:
                        raise Unsupported('unrestored permutation before H')
                    ops.append(('H', t))
                    continue
                pred = 1
                for q in controls:
                    pred = dd.combine('&', pred, changed.get(q, inputs.get(q, 0)))
                if t == minus:
                    if pred:
                        ops.append(('Z', pred))
                    continue
                base = inputs.get(t, 0)
                val = dd.combine('^', changed.get(t, base), pred)
                if val == base:
                    changed.pop(t, None)
                else:
                    changed[t] = val
            reject = changed.get(target, inputs.get(target, 0))
            support = set(dd.support[reject])
            for op, q in ops:
                support.update([q] if op == 'H' else dd.support[q])
            cache[f, target] = Test(frozenset(support), tuple(ops), reject)
        test = cache[f, target]
        if test.reject:
            tests.append(test)
    return tests, flip, len(frames)


def _constant_pass(test, counts, dd):
    """Prove a fresh-register matrix element is constant on shared labels."""
    fresh = {q for q in test.wires if counts[q] == 1}
    mixed = [q for op, q in test.frame if op == 'H']
    uniform = set(mixed)
    if not uniform <= fresh or len(uniform) != len(mixed):
        return None
    # Every H opens a new independent fair bit. Interspersed phase gates
    # change signs only. Shared bits are diagonal throughout the frame.
    memo = {0: F(0), 1: F(1)}

    def reject_rate(p):
        if p not in memo:
            q, lo, hi = dd.nodes[p]
            a = reject_rate(lo)
            if q in fresh and q not in uniform:
                memo[p] = a
            else:
                b = reject_rate(hi)
                if a is None or b is None:
                    memo[p] = None
                elif q in uniform:
                    memo[p] = (a+b)/2
                else:
                    memo[p] = a if a == b else None
        return memo[p]
    rate = reject_rate(test.reject)
    return None if rate is None else 1-rate


def _fold(tests, dd):
    """Remove adjacent equal projectors and factor out constant overlaps."""
    factors = []
    while True:
        unique = []
        for t in tests:
            if not unique or t != unique[-1]:
                unique.append(t)
        counts = Counter(q for t in unique for q in t.wires)
        tests = []
        for t in unique:
            value = _constant_pass(t, counts, dd)
            if value is None:
                tests.append(t)
            else:
                factors.append(value)
        if len(tests) == len(unique):
            return tests, tuple(factors)


@dataclass(frozen=True)
class Layer:
    wires: tuple
    # For each input class, the local forward and backward programs.
    programs: tuple
    # Class of each basis label to be passed on to the next layer.
    outgoing: tuple


def _declare(tests, dd, width, classes):
    runs = [(key, tuple(items)) for key, items in groupby(tests, key=lambda t: t.wires)]
    declarations, partitions = [], []
    seen, parent = set(), ()
    for i in range((len(runs)+1)//2):
        k = len(runs)-1-i
        support, left = runs[i]
        if support != runs[k][0]:
            raise Unsupported('unmatched outer supports')
        right = () if i == k else runs[k][1][::-1]
        fresh = tuple(sorted(support-seen))
        if not (support & seen) <= set(parent):
            raise Unsupported('control skips a layer')
        if len(fresh) > width:
            raise Unsupported('local width cap')
        if not fresh and i != k:
            raise Unsupported('no new local register')
        predicates = set()
        for t in left+right:
            predicates.add(t.reject)
            for op, q in t.frame:
                if op == 'H':
                    if q not in fresh:
                        raise Unsupported('control is mixed by H')
                else:
                    predicates.add(q)
        roots = tuple(sorted(predicates))
        signatures, ids = {}, []
        for x in range(1 << len(parent)):
            binding = {q: (x >> j) & 1 for j, q in enumerate(parent)}
            key = dd.bind(roots, binding)
            ids.append(signatures.setdefault(key, len(signatures)))
            if len(signatures) > classes:
                raise Unsupported('interface class cap')
        partitions.append(tuple(ids))
        programs = []
        for key in signatures:
            values = dict(zip(roots, key))
            programs.append((_program(left, values), _program(right, values)))
        declarations.append((fresh, tuple(programs)))
        parent = fresh
        seen.update(fresh)
    if not declarations:
        return ()
    partitions.append((0,)*(1 << len(parent)))
    return tuple(Layer(wires, programs, out)
                 for (wires, programs), out in zip(declarations, partitions[1:]))


def _program(tests, values):
    stack = []

    def push(g):
        if stack and stack[-1] == g and g[0] != 'P':
            stack.pop()
        else:
            stack.append(g)
    for test in tests:
        reject = values[test.reject]
        if not reject:
            continue
        frame = [(op, q if op == 'H' else values[q]) for op, q in test.frame]
        for g in frame:
            push(g)
        push(('P', reject))
        for g in reversed(frame):
            push(g)
    return tuple(stack)


def _matrix(layer, dd):
    pos = {q: i for i, q in enumerate(layer.wires)}
    size = 1 << len(pos)
    masks = {}

    def run(program):
        state, h = [1]+[0]*(size-1), 0
        for op, q in program:
            if op == 'H':
                step = 1 << pos[q]
                h += 1
                for start in range(0, size, step*2):
                    for j in range(start, start+step):
                        a, b = state[j], state[j+step]
                        state[j], state[j+step] = a+b, a-b
            else:
                if q not in masks:
                    masks[q] = dd.bits(q, pos)
                for j, on in enumerate(masks[q]):
                    if on:
                        state[j] = 0 if op == 'P' else -state[j]
        assert h % 2 == 0
        return state, h//2

    rows = []
    for left, right in layer.programs:
        u, a = run(left)
        v, b = (u, a) if left == right else run(right)
        row = [0]*(max(layer.outgoing)+1)
        for c, x, y in zip(layer.outgoing, u, v):
            row[c] += x*y
        row = tuple(F(x, 1 << (a+b)) for x in row)
        assert sum(map(abs, row)) <= 1
        rows.append(row)
    return tuple(rows)


@dataclass(frozen=True)
class Compiled:
    tests: int
    widths: tuple
    matrices: tuple
    flip: int
    nodes: int
    factors: tuple

    def sign(self):
        values = (F(1),)
        for matrix in reversed(self.matrices):
            values = tuple(sum(w*x for w, x in zip(row, values)) for row in matrix)
        sign = (-1)**self.flip * values[0]
        for factor in self.factors:
            sign *= factor
        return sign


def compile_circuit(circuit, output=0, *, width=12, classes=64, nodes=100000, fold=True):
    """Declare all interfaces first. Raise Unsupported on failed checks or caps."""
    dd = Predicates(nodes)
    try:
        tests, flip, count = _read(circuit, output, dd)
        tests, factors = _fold(tests, dd) if fold else (tests, ())
        layers = _declare(tests, dd, width, classes)
        matrices = tuple(_matrix(layer, dd) for layer in layers)
    except RecursionError as exc:
        raise Unsupported('predicate recursion depth') from exc
    return Compiled(count, tuple(len(l.wires) for l in layers), matrices, flip, len(dd.nodes), factors)


def solve(circuit, output=0, **limits):
    try:
        program = compile_circuit(circuit, output, **limits)
    except Unsupported as exc:
        return dict(label='UNRESOLVED', reason=str(exc))
    p = (1-program.sign())/2
    label = 'YES' if p >= F(2, 3) else 'NO' if p <= F(1, 3) else 'GAP'
    return dict(label=label, probability=p, program=program)
