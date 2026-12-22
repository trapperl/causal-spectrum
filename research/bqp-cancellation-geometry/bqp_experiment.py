#!/usr/bin/env python3
"""Exact classical quantum decision experiments, NOT a proof of P = BQP.

Gates: ('H', q), ('X', q), ('CX', c, t), ('CCX', c1, c2, t).
TOFFOLI and CNOT are aliases. Bit 0 is the least-significant input bit.
All probabilities are exact fractions; only Python's standard library is used.
Run: python bqp_experiment.py --test or --demo
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import gcd
import sys
from random import Random
from time import perf_counter
import argparse


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Stats:
    engine: str
    gates: int = 0
    peak: int = 1
    work: int = 0


def normalize(circuit, output, initial):
    if not isinstance(output, int) or output < 0 or initial < 0:
        raise ValueError('Invalid output or initial state')
    arity = {'H': 1, 'X': 1, 'CX': 2, 'CCX': 3}
    aliases = {'CNOT': 'CX', 'TOFFOLI': 'CCX'}
    result = []
    for name, *qs in circuit:
        name = aliases.get(name.upper(), name.upper())
        if (name not in arity or len(qs) != arity[name]
                or len(set(qs)) != len(qs)
                or any(not isinstance(q, int) or q < 0 for q in qs)):
            raise ValueError((name, qs))
        result.append((name, *qs))
    return result


def cone(circuit, output):
    """Discard gates outside the backward causal cone of the observable."""
    live = {output}
    keep = []
    for gate in reversed(circuit):
        if live.intersection(gate[1:]):
            keep.append(gate)
            live.update(gate[1:])
    return keep[::-1]


def parity(x):
    return x.bit_count() & 1


def permute(name, b, k):
    """Local basis permutation of a gate (controls precede target)."""
    controls = (1 << (k-1)) - 1
    return b ^ (1 << (k-1)) if b & controls == controls else b


def reference(circuit, output=0, initial=0, max_states=1 << 18):
    """Original sparse exact Schrodinger simulator for independent checks."""
    gates = normalize(circuit, output, initial)
    stats = Stats('statevector', len(gates))
    state = {initial: 1}
    for name, *qs in gates:
        new = defaultdict(int)
        t = 1 << qs[-1]
        controls = sum(1 << q for q in qs[:-1])
        stats.work += len(state)
        for b, a in state.items():
            if name == 'H':
                new[b & ~t] += a
                new[b | t] += -a if b & t else a
            else:
                new[b ^ t if b & controls == controls else b] += a
        state = {b:a for b,a in new.items() if a}
        stats.peak = max(stats.peak, len(state))
        if len(state) > max_states:
            raise BudgetExceeded(f'statevector exceeded {max_states} amplitudes')
    norm = sum(a*a for a in state.values())
    p = Fraction(sum(a*a for b,a in state.items() if b >> output & 1), norm)
    return p, stats


@lru_cache(None)
def local_rotation(name, x, z, k):
    """Expand U^dagger X^x Z^z U in the signed real Pauli basis.

    Return (denominator exponent, ((x', z', integer coefficient), ...)).
    For permutation gates, group the matrix entries by their XOR displacement,
    then obtain each group's coefficients with the Walsh transform.
    """
    if name == 'H':
        return 0, ((z, x, -1 if x & z else 1),)
    if not (x | z):
        return 0, ((0, 0, 1),)
    d = 1 << k
    groups = defaultdict(lambda: [0] * d)
    for b in range(d):
        u = permute(name, b, k)
        v = permute(name, u ^ x, k)  # gates are involutions
        groups[b ^ v][b] = -1 if parity(z & u) else 1
    terms = []
    for dx, a in groups.items():
        # Walsh-Hadamard transform, deliberately unnormalized.
        stride = 1
        while stride < d:
            for i in range(0, d, 2 * stride):
                for j in range(i, i + stride):
                    u, v = a[j], a[j + stride]
                    a[j], a[j + stride] = u + v, u - v
            stride *= 2
        terms.extend((dx, dz, c) for dz, c in enumerate(a) if c)
    shift = min(k, min((abs(c) & -abs(c)).bit_length()-1 for _,_,c in terms))
    return k-shift, tuple((a,b,c >> shift) for a,b,c in terms)


def pauli(circuit, output=0, initial=0, max_terms=100_000, interval=False):
    """Rotate only the output observable backward, merge and cancel terms.

    A Pauli word is (X bitmask, Z bitmask); coefficients share 2**exponent.
    Once a wire has no earlier gates it can be evaluated on its input bit.
    """
    gates = cone(normalize(circuit, output, initial), output)
    stats = Stats('pauli', len(gates))
    first = {}
    for i, gate in enumerate(gates):
        for q in gate[1:]:
            first.setdefault(q, i)
    terms = {(0, 1 << output): 1}
    exponent = 0

    def bounds():
        # Every surviving signed Pauli word has operator norm 1. The identity
        # has expectation exactly 1; all others lie in [-1,1]. Thus the
        # coefficient l1 norm bounds all contributions of the unprocessed prefix.
        identity = terms.get((0,0), 0)
        radius = sum(abs(c) for key,c in terms.items() if key != (0,0))
        den = 1 << exponent
        lower = max(Fraction(0), (1-Fraction(identity+radius,den))/2)
        upper = min(Fraction(1), (1-Fraction(identity-radius,den))/2)
        return lower, upper

    for i in range(len(gates)-1, -1, -1):
        name, *qs = gates[i]
        masks = [1 << q for q in qs]
        mask = sum(masks)
        retire = sum(1 << q for q in qs if first[q] == i)
        k = len(qs)
        # A common denominator accommodates every local expansion.
        rotations = {}
        def pack(a):
            return sum(1 << j for j, bit in enumerate(masks) if a & bit)
        def unpack(a):
            return sum(bit for j, bit in enumerate(masks) if a >> j & 1)
        for x,z in terms:
            key = (x & mask, z & mask)
            if key not in rotations:
                e, expansion = local_rotation(name, pack(x), pack(z), k)
                rotations[key] = e, [(unpack(a), unpack(b), c) for a,b,c in expansion]
        common = max((e for e,_ in rotations.values()), default=0)
        exponent += common
        new = defaultdict(int)
        for (x,z), coeff in terms.items():
            e, expansion = rotations[x & mask, z & mask]
            coeff <<= common-e
            for a,b,c in expansion:
                xx, zz = (x & ~mask) | a, (z & ~mask) | b
                stats.work += 1
                if xx & retire:
                    continue  # off-diagonal term has zero input expectation
                sign = -1 if parity(zz & retire & initial) else 1
                new[xx & ~retire, zz & ~retire] += coeff*c*sign
            if len(new) > max_terms * 2:
                raise BudgetExceeded(f'Pauli intermediate exceeded {max_terms*2} keys')
        terms = {key:c for key,c in new.items() if c}
        if not terms:
            half = Fraction(1,2)
            return ((half,half) if interval else half), stats
        stats.peak = max(stats.peak, len(terms))
        if len(terms) > max_terms:
            raise BudgetExceeded(f'Pauli expansion exceeded {max_terms} terms')
        shift = min(exponent, min((abs(c)&-abs(c)).bit_length()-1 for c in terms.values()))
        if shift:
            exponent -= shift
            terms = {key:c >> shift for key,c in terms.items()}
        if interval:
            lo,hi = bounds()
            if lo >= Fraction(2,3) or hi <= Fraction(1,3):
                return (lo,hi), stats  # exact proof without processing all gates
    numerator = sum(c * (-1 if parity(z & initial) else 1)
                    for (x,z),c in terms.items() if not x)
    p = (1-Fraction(numerator, 1 << exponent))/2
    return ((p,p) if interval else p), stats


@dataclass(frozen=True)
class Factor:
    scope: tuple
    values: tuple


def make_factor(args, fn):
    """A variable encodes ket/bra bit pair, radix 4. Negative IDs are constants."""
    scope = tuple(dict.fromkeys(v for v in args if v >= 0))
    shifts = [2*scope.index(v) if v >= 0 else None for v in args]
    vals = tuple(fn(*[i >> s & 3 if s is not None else -v-1
                      for v,s in zip(args, shifts)])
                 for i in range(1 << (2*len(scope))))
    return Factor(scope, vals)


def tensor(circuit, output=0, initial=0, max_width=8, max_work=8_000_000):
    """Contract a double-layer tensor network using greedy variable elimination.

    Put a factor only on each gate's local wires, instead of representing the
    global state. All tensor entries are integers; each H contributes 1/2 to
    the final normalization of the ket/bra product.
    """
    gates = cone(normalize(circuit, output, initial), output)
    stats = Stats('tensor', len(gates))
    wires = {output, *(q for g in gates for q in g[1:])}
    last = {q: -1-3*(initial >> q & 1) for q in wires}
    factors, buckets = {}, defaultdict(set)
    serial, var, hadamards, scalar = 0, 0, 0, 1

    def add(f):
        nonlocal serial, scalar
        if not f.scope:
            scalar *= f.values[0]
            return
        factors[serial] = f
        for v in f.scope:
            buckets[v].add(serial)
        serial += 1

    def remove(fid):
        f = factors.pop(fid)
        for v in f.scope:
            buckets[v].remove(fid)
            if not buckets[v]:
                del buckets[v]
        return f

    for name, *qs in gates:
        target = qs[-1]
        args = tuple(last[q] for q in qs) + (var,)
        if name == 'H':
            hadamards += 1
            add(make_factor(args, lambda a,b: -1 if parity(a & b) else 1))
        else:
            def relation(*a):
                toggle = 3
                for control in a[:-2]:
                    toggle &= control
                return int(a[-1] == a[-2] ^ toggle)
            add(make_factor(args, relation))
        last[target] = var
        var += 1
    for q, v in last.items():
        if q == output:
            add(make_factor((v,), lambda b: (1 if b == 0 else -1 if b == 3 else 0)))
        else:
            add(make_factor((v,), lambda b: int(b in (0,3))))

    while buckets and scalar:
        def neighbors(v):
            return set().union(*(factors[fid].scope for fid in buckets[v]))
        v = min(buckets, key=lambda u:(len(neighbors(u)), len(buckets[u]), u))
        union = neighbors(v)
        other = tuple(sorted(union-{v}))
        width = len(union)
        entries = 1 << (2*width)
        stats.peak = max(stats.peak, entries)
        if width > max_width or stats.work+entries > max_work:
            raise BudgetExceeded(f'tensor needs width {width} ({entries} entries) or exceeds work budget')
        stats.work += entries
        fs = [remove(fid) for fid in list(buckets[v])]
        # Index projection maps from each outer assignment to a factor's axes.
        offsets = []
        for f in fs:
            dest = 2*f.scope.index(v)
            proj = [0]
            for u in other:
                step = 1 << (2*f.scope.index(u)) if u in f.scope else 0
                proj = [p + j*step for j in range(4) for p in proj]
            offsets.append((f.values, proj, dest))
        values = []
        for i in range(entries//4):
            acc = 0
            for j in range(4):
                term = 1
                for vals, proj, dest in offsets:
                    term *= vals[proj[i] | (j << dest)]
                    if not term:
                        break
                acc += term
            values.append(acc)
        add(Factor(other, tuple(values)))
    return (1-Fraction(scalar, 1 << hadamards))/2, stats



def cancel_involutions(gates):
    """Cancel identical self-inverse gates separated only by disjoint gates.

    Wire stacks expose exactly which gates can be commuted past one another.
    This is a linear-size exact rewrite, not a search over all circuit identities.
    """
    stacks = defaultdict(list)
    alive = {}
    for i, gate in enumerate(gates):
        qs = gate[1:]
        prev = stacks[qs[0]][-1] if stacks[qs[0]] else None
        if (prev is not None and alive[prev] == gate and
                all(stacks[q] and stacks[q][-1] == prev for q in qs)):
            for q in qs:
                stacks[q].pop()
            del alive[prev]
        else:
            alive[i] = gate
            for q in qs:
                stacks[q].append(i)
    return list(alive.values())


class Diagram:
    """Canonical weighted decision diagram for integer amplitude functions.

    Edge (w, node) means w times that node's function. Terminal 0 denotes 1.
    Equal children remove a variable; proportional subfunctions share a node
    after dividing integer weights by their signed greatest common divisor.
    Variables have a fixed order, increasing from root to leaf.
    """
    zero = (0, 0)
    one = (1, 0)

    def __init__(self, n, max_nodes):
        self.n, self.max_nodes = n, max_nodes
        self.nodes = [None]
        self.unique = {}
        self.work = 0
        for method in ('add', 'restrict', 'mux', 'norm'):
            setattr(self, method, lru_cache(maxsize=max_nodes)(getattr(self, method)))

    def top(self, edge):
        return self.nodes[edge[1]][0] if edge[1] else self.n

    def scale(self, edge, a):
        return (a*edge[0], edge[1]) if a and edge[0] else self.zero

    def mk(self, q, a, b):
        self.work += 1
        if a == b:
            return a
        g = gcd(a[0], b[0])
        if (a[0] or b[0]) < 0:
            g = -g
        key = (q, (a[0]//g, a[1]), (b[0]//g, b[1]))
        idx = self.unique.get(key)
        if idx is None:
            if len(self.nodes) >= self.max_nodes:
                raise BudgetExceeded(f'decision diagram reached {self.max_nodes} nodes')
            idx = len(self.nodes)
            self.unique[key] = idx
            self.nodes.append(key)
        return (g, idx)

    def split(self, edge, q):
        if self.top(edge) > q:
            return edge, edge
        assert self.top(edge) == q
        _, a, b = self.nodes[edge[1]]
        return self.scale(a, edge[0]), self.scale(b, edge[0])

    def add(self, a, b):
        if not a[0]:
            return b
        if not b[0]:
            return a
        if a[1] == b[1]:
            w = a[0]+b[0]
            return (w, a[1]) if w else self.zero
        q = min(self.top(a), self.top(b))
        a0, a1 = self.split(a, q)
        b0, b1 = self.split(b, q)
        return self.mk(q, self.add(a0,b0), self.add(a1,b1))

    def restrict(self, f, q, bit):
        t = self.top(f)
        if t > q:
            return f
        a,b = self.split(f,t)
        if t == q:
            return b if bit else a
        return self.mk(t, self.restrict(a,q,bit), self.restrict(b,q,bit))

    def mux(self, q, a, b):
        """Select a for q=0 or b for q=1; a and b are independent of q."""
        if a == b:
            return a
        t = min(self.top(a), self.top(b))
        if t > q:
            return self.mk(q,a,b)
        assert t < q
        a0,a1 = self.split(a,t)
        b0,b1 = self.split(b,t)
        return self.mk(t, self.mux(q,a0,b0), self.mux(q,a1,b1))

    def norm(self, node, start):
        if not node:
            return 1 << (self.n-start)
        q,a,b = self.nodes[node]
        value = sum(w*w*self.norm(i,q+1) for w,i in (a,b) if w)
        return value << (q-start)

    def norm_edge(self, f):
        return f[0]**2*self.norm(f[1],0) if f[0] else 0


def decision_diagram(circuit, output=0, initial=0, max_nodes=100_000):
    """Forward simulation that merges proportional amplitude subfunctions."""
    gates = cone(cancel_involutions(normalize(circuit, output, initial)), output)
    wires = sorted({output, *(q for g in gates for q in g[1:])})
    n = len(wires)
    # Avoid uncontrolled recursion on deep diagrams; other engines handle them.
    if n > 600:
        raise BudgetExceeded('decision diagram wire limit is 600')
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_limit, 5*n+100))
    try:
        return _diagram_run(gates, wires, output, initial, max_nodes)
    finally:
        sys.setrecursionlimit(old_limit)


def _diagram_run(gates, wires, output, initial, max_nodes):
    index = dict(zip(wires, range(len(wires))))
    d = Diagram(len(wires), max_nodes)
    state = d.one
    for q in reversed(wires):
        state = d.mk(index[q], d.zero, state) if initial >> q & 1 else d.mk(index[q], state, d.zero)
    for name,*qs in gates:
        target = index[qs[-1]]
        a,b = d.restrict(state,target,0), d.restrict(state,target,1)
        if name == 'H':
            state = d.mux(target,d.add(a,b),d.add(a,d.scale(b,-1)))
        elif name == 'X':
            state = d.mux(target,b,a)
        else:
            swapped = d.mux(target,b,a)
            delta = d.add(swapped,d.scale(state,-1))
            for control in qs[:-1]:
                q = index[control]
                delta = d.mux(q,d.zero,d.restrict(delta,q,1))
            state = d.add(state,delta)
    a,b = d.restrict(state,index[output],0),d.restrict(state,index[output],1)
    p0,p1 = d.norm_edge(a),d.norm_edge(b)
    return Fraction(p1,p0+p1), Stats('diagram',len(gates),len(d.nodes),d.work)

def solve(circuit, output=0, initial=0, engine='auto'):
    """Return probability and statistics. No approximation or guessed result."""
    circuit = list(circuit)
    engines = {'pauli': pauli, 'tensor': tensor, 'diagram': decision_diagram, 'statevector': reference}
    if engine != 'auto':
        return engines[engine](circuit, output, initial)
    circuit = cancel_involutions(normalize(circuit, output, initial))
    failures = []
    for f in (pauli, decision_diagram, tensor, reference):
        try:
            return f(circuit, output, initial)
        except BudgetExceeded as e:
            failures.append(str(e))
    raise BudgetExceeded('; '.join(failures))


def decide(circuit, output=0, initial=0):
    """Decide a promised BQP circuit instance; reject outside the promise gap."""
    circuit = list(circuit)
    try:
        (lo,hi), stats = pauli(cancel_involutions(normalize(circuit,output,initial)),
                              output,initial,interval=True)
        if lo >= Fraction(2,3):
            return True
        if hi <= Fraction(1,3):
            return False
        if lo == hi:
            raise ValueError(f'Outside BQP promise gap: p={lo}')
    except BudgetExceeded:
        pass
    p, _ = solve(circuit, output, initial)
    if p >= Fraction(2,3):
        return True
    if p <= Fraction(1,3):
        return False
    raise ValueError(f'Outside BQP promise gap: p={p}')


def random_circuit(n, depth, rng):
    result = []
    for _ in range(depth):
        gate, k = rng.choice([('H',1),('X',1),('CX',2),('CCX',3)])
        result.append((gate, *rng.sample(range(n), k)))
    return result


def test():
    rng = Random(42)
    cases = 0
    for n in range(3,8):
        for _ in range(70):
            gates = random_circuit(n, rng.randint(1,35), rng)
            output, initial = rng.randrange(n), rng.randrange(1 << n)
            expected, _ = reference(gates, output, initial)
            got, _ = pauli(gates, output, initial)
            assert expected == got, (gates, expected, got)
            (lo,hi), _ = pauli(gates, output, initial, interval=True)
            assert lo <= expected <= hi, (gates, expected, lo, hi)
            got, _ = decision_diagram(gates, output, initial)
            assert expected == got, (gates, expected, got)
            assert reference(cancel_involutions(gates), output, initial)[0] == expected
            # Tensor checks on smaller circuits to keep test quick.
            if n <= 5:
                got, _ = tensor(gates, output, initial, max_width=10)
                assert expected == got, (gates, expected, got)
            cases += 1
    assert pauli([], 2, 4)[0] == 1
    assert tensor([], 2, 4)[0] == 1
    assert decide([('H',0),('H',1),('X',0),('X',1),('CCX',0,1,2),('X',2)],2)
    print(f'PASS: {cases} random circuits: Pauli and diagram cross-checked against statevector; 210 also tensor.')


def report(label, circuit, output, methods, initial=0):
    print(f'\n{label}: {len(circuit)} gates')
    for name, fn in methods:
        start = perf_counter()
        try:
            p, stats = fn(circuit, output, initial)
            print(f'  {name:12s} p={str(p):24s} peak={stats.peak:8,d} work={stats.work:10,d}  {perf_counter()-start:.3f}s')
        except BudgetExceeded as e:
            print(f'  {name:12s} BUDGET EXCEEDED: {e} ({perf_counter()-start:.3f}s)')


def demo():
    # Every H creates a factor-of-two statevector expansion; the observable
    # depends on all qubits via a parity chain, so cone pruning alone won't help.
    n = 1000
    parity_chain = [('H',q) for q in range(n)] + [('CX',q,q+1) for q in range(n-1)]
    report('Connected 1,000-qubit parity chain', parity_chain, n-1,
           [('pauli',pauli),('tensor',tensor),('diagram',decision_diagram),('statevector',reference)])
    # Non-Clifford gates; output is OR of two fair bits copied down a long chain.
    n = 400
    biased = [('H',0),('H',1),('X',0),('X',1),('CCX',0,1,2),('X',2)]
    biased += [('CX',q,q+1) for q in range(2,n-1)]
    # Keep many genuine branches, then uncompute locally. Final observable
    # is still biased, but intermediate state has 2**(n-2) nonzero amplitudes.
    large = [('H',q) for q in range(3,n)] + [('H',q) for q in reversed(range(3,n))] + biased
    report('400-qubit biased non-Clifford circuit', large, n-1,
           [('pauli',pauli),('tensor',tensor),('diagram',decision_diagram),('statevector',reference)])
    # Dense superposition, but its repeated proportional subfunctions collapse.
    n = 300
    structured = [('H',q) for q in range(n)]
    structured += [('CCX',q,q+1,q+2) for q in range(n-2)]
    structured += [('H',q) for q in range(n)] + [('X',n-1)]
    report('300-qubit structured Toffoli chain', structured, n-1,
           [('pauli',pauli),('tensor',tensor),('diagram',decision_diagram),('statevector',reference)])
    rng = Random(9)
    hard = [('H',q) for q in range(22)] + random_circuit(22, 320, rng)
    report('22-qubit random mixed-gate stress test', hard, 0,
           [('pauli',pauli),('tensor',tensor),('diagram',decision_diagram),('statevector',reference)])
    # A genuine promised instance with an unresolved hard subcircuit. The
    # exact acceptance probability depends on the hard circuit but the answer
    # does not: OR'ing its output with two independent fair bits gives p>=3/4.
    guarded = hard + [('H',22),('H',23),('X',22),('X',23),('CCX',22,23,24),
                      ('X',0),('CCX',24,0,25),('X',25)]
    start = perf_counter()
    (lo,hi), st = pauli(guarded,25,interval=True)
    assert lo >= Fraction(2,3) and decide(guarded,25)
    print(f'\n26-qubit promised stress circuit: exact p in [{lo}, {hi}], '
          f'answer YES; peak={st.peak}; work={st.work}; {perf_counter()-start:.3f}s')
    echo = hard + hard[::-1] + [('X',0)]
    report('Promised mirrored stress circuit, after exact cancellation',
           cancel_involutions(echo), 0, [('pauli',pauli)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--demo', action='store_true')
    args = parser.parse_args()
    if args.test:
        test()
    if args.demo or not args.test:
        demo()
