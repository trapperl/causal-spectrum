"""Compile signed sums to a layered program with calls shared up to bit flips."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import bitlist, toggle
from block_compiler import solve as previous
from function_compiler import Unsupported
from joint_compiler import combine
from predictive_compiler import forecast, quadratic_sum, _rank


def shifted(p, v):
    """P(x+v) as a Boolean polynomial, for degree at most three."""
    if not v:
        return p
    out = set(p)
    for m in p:
        active = m & v
        sub = active
        while sub:
            toggle(out, m ^ sub)
            sub = (sub-1) & active
    return frozenset(out)


def _eliminate(rows, terms, vector=0):
    # Every row comes with a displacement witnessing it. Keep the nonpivots.
    rest = set()
    while terms:
        pivot = max(terms)
        if pivot in rows:
            row, v = rows[pivot]
            terms ^= row
            vector ^= v
        else:
            rest.add(pivot)
            terms = terms - {pivot}
    return frozenset(rest), vector


def _system(images):
    rows, kernel = {}, []
    for v, image in images:
        residue, witness = _eliminate(rows, image, v)
        if residue:
            rows[max(residue)] = residue, witness
        else:
            kernel.append(witness)
    return rows, kernel


def _degree(p, d):
    return frozenset(m for m in p if m.bit_count() == d)


class Translations:
    """One shared first elimination per layer, second elimination per quadratic."""
    def __init__(self, live, cubic):
        self.cubic = cubic
        columns = {b: set() for b in bitlist(live)}
        for m in cubic:
            for b in bitlist(m):
                columns[b].add(m ^ b)
        self.rows, self.kernel = _system(columns.items())
        self.linear = {}

    def normalize(self, p):
        """Return (key, sign, shift). A zero sign certifies exact cancellation."""
        q, v = _eliminate(self.rows, _degree(p, 2))
        f = shifted(p, v)
        if q not in self.linear:
            base = self.cubic | q
            self.linear[q] = _system((a, _degree(shifted(base, a) ^ base, 1))
                                     for a in self.kernel)
        rows, stabilizers = self.linear[q]
        _, u = _eliminate(rows, _degree(f, 1))
        g = shifted(f, u)
        for a in stabilizers:
            if sum((m & a) == m for m in g if m) & 1:
                return None, 0, a
        return g - {0}, (-1 if 0 in g else 1), v ^ u


def _restrict(p, bit, value):
    rest = {m for m in p if not m & bit}
    if value:
        rest.symmetric_difference_update(m ^ bit for m in p if m & bit)
    return frozenset(rest)


def declaration(plan):
    """Use declaration order, releasing each multiplier after its last input."""
    live, p = combine(plan)
    after = {}
    for selector, check in zip(bitlist(live ^ plan.live), plan.checks):
        last = max(check).bit_length()
        after.setdefault(last, []).append(selector)
    order = list(after.get(0, ()))
    for b in bitlist(plan.live):
        order.append(b)
        order.extend(after.get(b.bit_length(), ()))
    return live, p, tuple(order)


def _preserve(space, derivative):
    """Intersect a direction space with the periods of one quadratic."""
    rows = {}
    for m in derivative:
        if m.bit_count() == 2:
            for b in bitlist(m):
                rows[b] = rows.get(b, 0) ^ (m ^ b)
    # D_v derivative has zero linear part iff v annihilates every polar row.
    space = list(space)
    for row in rows.values():
        pivot = next((v for v in space if (v & row).bit_count() & 1), 0)
        if pivot:
            space = [v ^ pivot if (v & row).bit_count() & 1 else v
                     for v in space if v != pivot]
    # On this kernel the remaining constant difference is a linear functional.
    if not any(derivative):
        return space
    pivot, keep = 0, []
    for v in space:
        if sum((m & v) == m for m in derivative if m) & 1:
            if not pivot:
                pivot = v
                continue
            v ^= pivot
        keep.append(v)
    return keep


def width_bounds(live, poly, order):
    """For each cut return log2 of an upper bound on the number of functions."""
    order = tuple(order)
    if live < 0 or sorted(order) != list(bitlist(live)):
        raise ValueError('order must be a permutation of live one-bit masks')
    derivatives = {b: [] for b in order}
    for m in poly:
        if m < 0 or m & ~live or m.bit_count() > 3:
            raise ValueError('expected a cubic or lower polynomial on live bits')
        for b in bitlist(m):
            derivatives[b].append(m ^ b)
    prefix, space = live, list(order)
    bounds = [0]
    for b in reversed(order):
        prefix ^= b
        space = _preserve(space, derivatives[b])
        bounds.append(prefix.bit_count() - _rank(v & prefix for v in space))
    return tuple(reversed(bounds))


def _read(values, handle):
    if not handle:
        return 0
    return values[handle-1] if handle > 0 else -values[-handle-1]


@dataclass(frozen=True)
class Program:
    # Handles are signed, one-based IDs in the next layer. Zero is exact zero.
    root: int
    code: tuple
    live: int
    leaves: tuple

    def count(self):
        values = [quadratic_sum(self.live, p) for p in self.leaves]
        for bit, layer in reversed(self.code):
            values = [_read(values, a) + _read(values, b) for a, b in layer]
        return _read(values, self.root)


def compile_sum(live, poly, order=None, *, probes=10000, translate=True, stats=None):
    """Build all calls before evaluation. The cap charges every key request."""
    if type(probes) is not int or probes < 0:
        raise ValueError('expected a nonnegative probe limit')
    p = frozenset(poly)
    if live < 0 or any(m < 0 or m & ~live or m.bit_count() > 3 for m in p):
        raise ValueError('expected a cubic or lower polynomial on live bits')
    order = tuple(bitlist(live)) if order is None else tuple(order)
    if sorted(order) != list(bitlist(live)):
        raise ValueError('order must be a permutation of live one-bit masks')
    if stats is None:
        stats = Counter()
    code, cubic = [], _degree(p, 3)
    current = [p]
    root = 1
    spent = 0
    for depth in range(len(order)+1):
        index, functions = {}, []
        normal = None
        def intern(f):
            nonlocal normal, spent
            if spent >= probes:
                raise Unsupported('reuse probe limit')
            spent += 1
            stats['probes'] += 1
            if translate:
                if normal is None:
                    normal = Translations(live, cubic)
                key, sign, shift = normal.normalize(f)
                if not sign:
                    stats['zero proofs'] += 1
                    return 0
                stats['nonzero shifts'] += bool(shift)
            else:
                key, sign = f - {0}, -1 if 0 in f else 1
            if key not in index:
                functions.append(key)
                index[key] = len(functions)
                stats['functions'] += 1
            else:
                stats['hits'] += 1
            return sign * index[key]

        if depth == 0:
            root = intern(p)
        else:
            layer = []
            for f in current:
                a, b = (intern(_restrict(f, bit, val)) for val in (0, 1))
                layer.append((a, b))
            code.append((bit, tuple(layer)))
        stats['peak'] = max(stats['peak'], len(functions))
        if not functions or not cubic:
            stats['leaves'] += len(functions)
            stats['layers'] += len(code)
            return Program(root, tuple(code), live, tuple(functions))
        current = functions
        bit = order[depth]
        live ^= bit
        cubic = frozenset(m for m in cubic if not m & bit)
    raise AssertionError('unreachable')


@dataclass(frozen=True)
class CircuitProgram:
    body: Program | None
    exponent: int
    order: tuple
    bounds: tuple
    probe_bound: int

    def probability(self):
        if self.body is None:
            return Fraction(1, 2)
        return (1 - Fraction(self.body.count(), 1 << self.exponent))/2


def _plan(live, poly, initial, stats, limit):
    # Stop looking once a schedule is guaranteed to fit.
    plain = tuple(bitlist(live))
    candidates = (initial, initial[::-1], plain, plain[::-1])
    best = None
    for order in dict.fromkeys(candidates):
        stats['orders'] += 1
        bounds = width_bounds(live, poly, order)
        pos = {b: i+1 for i, b in enumerate(order)}
        stop = max((min(pos[b] for b in bitlist(m)) for m in _degree(poly, 3)), default=0)
        cost = 1 + 2*sum(1 << d for d in bounds[:stop])
        if best is None or cost < best[0]:
            best = cost, order, bounds
        if cost <= limit:
            break
    return best


def compile_circuit(circuit, output=0, *, probes=10000, variables=2048, stats=None):
    """Compile from gates without evaluating the resulting program."""
    if type(probes) is not int or probes < 0:
        raise ValueError('expected a nonnegative probe limit')
    if stats is None:
        stats = Counter()
    plan = forecast(circuit, output, variables=variables, reorder=False)
    if plan.impossible:
        return CircuitProgram(None, 0, (), (), 0)
    live, poly, initial = declaration(plan)
    bound, order, bounds = _plan(live, poly, initial, stats, probes)
    stats['certified'] += int(bound <= probes)
    body = compile_sum(live, poly, order, probes=probes, stats=stats)
    return CircuitProgram(body, plan.hadamards + len(plan.checks), order, bounds, bound)


def solve(circuit, output=0, *, probes=10000, variables=2048, fallback=True,
          **block_limits):
    """Try the reuse pass, retaining a separate ledger for any block fallback."""
    gates = list(circuit)
    stats = Counter()
    try:
        program = compile_circuit(gates, output, probes=probes,
                                  variables=variables, stats=stats)
        prob = program.probability()
    except (Unsupported, RecursionError) as exc:
        if fallback:
            result = previous(gates, output, variables=variables, **block_limits)
            result.update(reuse_stats=dict(stats), reuse_stop=str(exc))
            return result
        return dict(label='UNRESOLVED', reason=str(exc), stats=dict(stats))
    assert 0 <= prob <= 1
    label = 'YES' if prob >= Fraction(2, 3) else 'NO' if prob <= Fraction(1, 3) else 'GAP'
    return dict(label=label, probability=prob, stats=dict(stats),
                method='reuse' if program.body else 'inconsistent', program=program)


def _forced_tests(stream, position, value):
    """A sound, deliberately incomplete bit analysis. None means unknown."""
    wires = {}
    for i, (op, *qs) in enumerate(stream):
        if op == 'TEST':
            if wires.get(qs[0], 0) != 0:
                return False
            continue
        target = qs[-1]
        if op == 'H':
            wires[target] = value if i == position else None
            continue
        controls = [wires.get(q, 0) for q in qs[:-1]]
        if 0 in controls:
            continue
        old = wires.get(target, 0)
        wires[target] = None if old is None or None in controls else old ^ 1
    return True


def decision_pass(circuit, output=0, *, stats=None):
    """Prove a side without an exact count for private masks and fresh H gates."""
    from projection_influence import extract
    if stats is None:
        stats = Counter()
    read = extract(circuit, output)
    if read is None:
        return None
    stream, flip, _ = read
    touched, coins = set(), []
    for i, (op, *qs) in enumerate(stream):
        if op == 'H':
            if qs[0] in touched:
                return None
            coins.append(i)
        touched.update(qs[:1] if op == 'TEST' else qs)
    for i in coins:
        for value in (0, 1):
            stats['guard trials'] += 1
            if _forced_tests(stream, i, value):
                interval = (Fraction(3, 4), Fraction(1)) if flip else (Fraction(0), Fraction(1, 4))
                return dict(label='YES' if flip else 'NO', interval=interval,
                            method='guard', witness=(i, value), stats=dict(stats))
    return None


def decide(circuit, output=0, **limits):
    """Use the cheaper decision contract when possible. Otherwise call solve."""
    gates = list(circuit)
    stats = Counter()
    result = decision_pass(gates, output, stats=stats)
    if result is not None:
        return result
    result = solve(gates, output, **limits)
    result['decision_stats'] = dict(stats)
    return result
