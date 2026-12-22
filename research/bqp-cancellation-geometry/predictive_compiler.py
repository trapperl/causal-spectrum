"""Forecast ordered diagram growth and compile a bounded sum of quadratic signs.

A polynomial is a frozenset of monomial bit masks. XOR is symmetric
difference. Mask zero is the constant one. No diagram is built by forecast().
"""
from dataclasses import dataclass
from fractions import Fraction as F

from bqp_experiment_v5 import bitlist, cone, normalize, substitute, toggle
from function_compiler import Unsupported, compile_circuit as nested
from projection_influence import extract
from rewrite_compiler import _by_next_use, compile_paths

ZERO = frozenset()
ONE = frozenset([0])


def _quadratic(p):
    return frozenset(m for m in p if m.bit_count() == 2)


def _product(a, b):
    """Product in GF(2) with x^2=x. Both arguments must be affine."""
    out = set()
    for x in a:
        for y in b:
            toggle(out, x | y)
    return frozenset(out)


def _rank(rows):
    basis = {}
    for row in rows:
        while row:
            i = row.bit_length()
            if i not in basis:
                basis[i] = row
                break
            row ^= basis[i]
    return len(basis)


def cut_rank(edges, left):
    """Rank over GF(2) of quadratic terms crossing this variable cut."""
    rows = {}
    for e in edges:
        a = e & left
        if a and a != e:
            rows[a] = rows.get(a, 0) ^ (e ^ a)
    return _rank(rows.values())


@dataclass(frozen=True)
class Warning:
    rank: int = 0
    operation: int = 0
    wire: int = -1
    split: int = 0

    @property
    def minimum_nodes(self):
        return 1 << self.rank


def _inspect(warning, p, aliases, operation, wire):
    # Variables are allocated in order. Omit all signals still depending on
    # auxiliary bits, since these bits were absent in the original diagram.
    if len(p) <= warning.rank or any(m & aliases for m in p):
        return warning
    edges = _quadratic(p)
    if len(edges) <= warning.rank:
        return warning
    support = 0
    for e in edges:
        support |= e
    order = list(bitlist(support))
    left = 0
    for i, x in enumerate(order, 1):
        left |= x
        if min(i, len(order)-i) <= warning.rank:
            continue
        r = cut_rank(edges, left)
        if r > warning.rank:
            warning = Warning(r, operation, wire, i)
    return warning


def _declare(gates, output, reorder, limit):
    read = extract(gates, output)
    if read is not None and len({g[2] for g in read[0] if g[0] == 'TEST'}) <= 1:
        stream, flip, _ = read
        end = max((i+1 for i, g in enumerate(stream) if g[0] == 'TEST'), default=0)
        stream = stream[:end]
        masked = True
    else:
        stream, flip, masked = cone(gates, output), 0, False
    if reorder:
        stream = _by_next_use(stream)
    # Reject an impossible variable budget before constructing any forms.
    if limit is not None and 2*sum(g[0] == 'H' for g in stream) > limit:
        raise Unsupported('symbolic variable cap')
    values = [{}, {}]
    checks, names = set(), {}
    phase = ONE if flip else ZERO
    live = aliases = h = 0
    warning = Warning()

    def fresh():
        nonlocal live
        if limit is not None and live.bit_length() >= limit:
            raise Unsupported('symbolic variable cap')
        x = live+1
        live |= x
        return frozenset([x])

    def affine(p):
        nonlocal aliases
        part = _quadratic(p)
        if not part:
            return p
        if part not in names:
            names[part] = fresh()
            aliases |= next(iter(names[part]))
            checks.add(names[part] ^ part)
        return (p ^ part) ^ names[part]

    def multiply(a, b):
        if not a or not b:
            return ZERO
        if a == ONE or a == b:
            return b
        if b == ONE:
            return a
        return _product(affine(a), affine(b))

    for i, (op, *args) in enumerate(stream, 1):
        if op == 'TEST':
            checks.add(values[0].get(args[0], ZERO))
            continue
        t = args[-1]
        if op == 'H':
            h += 1
        for side, path in enumerate(values):
            old = path.get(t, ZERO)
            if op == 'H':
                y = fresh()
                phase ^= multiply(old, y)
                path[t] = y
            else:
                control = ONE
                for q in args[:-1]:
                    control = multiply(control, path.get(q, ZERO))
                path[t] = old ^ control
                if side == 0:
                    warning = _inspect(warning, path[t], aliases, i, t)
    if not masked:
        phase ^= values[0].get(output, ZERO)
    for q, p in values[0].items():
        checks.add(p ^ values[1][q])
    return warning, h, live, phase, checks-{ZERO}, len(names)


def _basis(checks):
    """Row operations on whole equations, using degree-two pivots first."""
    rows = {}
    for p in sorted(checks, key=lambda p: (len(p), sorted(p))):
        while p:
            m = max(p, key=lambda t: (t.bit_count(), t))
            if m not in rows:
                rows[m] = p
                break
            p ^= rows[m]
    return rows


def _simplify(live, phase, checks):
    while checks:
        rows = _basis(checks)
        if 0 in rows:
            return 0, ZERO, (), True
        pivot = next((x for x in rows if x.bit_count() == 1), None)
        if pivot is not None:
            value = rows.pop(pivot) ^ {pivot}
            phase = substitute(phase, pivot, value)
            checks = {substitute(p, pivot, value) for p in rows.values()}-{ZERO}
            live ^= pivot
            continue
        # If x occurs only linearly everywhere, x=q can itself be quadratic
        # without raising any degree. Use row XOR to remove it from all uses.
        coupled = 0
        for p in [phase, *rows.values()]:
            for m in _quadratic(p):
                coupled |= m
        pivot = next(((x, p) for p in rows.values() for x in sorted(p)
                      if x.bit_count() == 1 and not (x & coupled)), None)
        if pivot is None:
            return live, phase, tuple(rows.values()), False
        x, equation = pivot
        phase = phase ^ equation if x in phase else phase
        checks = {p ^ equation if x in p else p for p in rows.values()}-{ZERO}
        live ^= x
    return live, phase, (), False


def quadratic_sum(live, p):
    """Sum (-1)^p over all live variables, including absent variables."""
    power = 0
    while True:
        edge = next((m for m in p if m.bit_count() == 2), None)
        if edge is None:
            if p-{0}:
                return 0
            return (-1 if 0 in p else 1) << (power+live.bit_count())
        x, y = tuple(bitlist(edge))
        a, b, rest = set(), set(), set()
        for m in p-{edge}:
            if m & x:
                a.add(m ^ x)
            elif m & y:
                b.add(m ^ y)
            else:
                rest.add(m)
        p = frozenset(rest) ^ _product(a, b)
        live ^= edge
        power += 1


@dataclass(frozen=True)
class Forecast:
    warning: Warning
    hadamards: int
    aliases: int
    live: int
    phase: frozenset
    checks: tuple
    impossible: bool

    @property
    def evaluations(self):
        return 0 if self.impossible else 1 << len(self.checks)

    def sign(self, budget=256):
        if self.evaluations > budget:
            raise Unsupported('quadratic evaluation cap')
        if self.impossible:
            return F(0)
        total, p = 0, self.phase
        for j in range(self.evaluations):
            if j:
                # Consecutive Gray codes differ at the lowest set bit of j.
                p ^= self.checks[(j & -j).bit_length()-1]
            total += quadratic_sum(self.live, p)
        return F(total, 1 << (self.hadamards+len(self.checks)))


def forecast(circuit, output=0, *, reorder=True, variables=2048):
    """Scan the selected path order and price the alternative before evaluation."""
    gates = normalize(circuit, output, 0)
    warning, h, live, phase, checks, names = _declare(gates, output, reorder, variables)
    return Forecast(warning, h, names, *_simplify(live, phase, checks))


def solve(circuit, output=0, *, nodes=100000, budget=256, variables=2048):
    """Price the quadratic route first. Avoid a provably over-budget path pass."""
    gates = normalize(circuit, output, 0)
    plan = None
    try:
        plan = forecast(gates, output, variables=variables)
        sign, method = plan.sign(budget), 'quadratic'
    except Unsupported:
        try:
            sign, method = nested(gates, output, nodes=nodes).sign(), 'nested'
        except Unsupported:
            if plan is not None and plan.warning.minimum_nodes > nodes:
                return dict(label='UNRESOLVED', reason='predicted diagram overflow', plan=plan)
            try:
                sign, method = compile_paths(gates, output, nodes=nodes).sign(), 'path'
            except Unsupported as exc:
                return dict(label='UNRESOLVED', reason=str(exc), plan=plan)
    p = (1-sign)/2
    assert 0 <= p <= 1
    label = 'YES' if p >= F(2, 3) else 'NO' if p <= F(1, 3) else 'GAP'
    return dict(label=label, probability=p, method=method, plan=plan)
