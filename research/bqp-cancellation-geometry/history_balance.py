"""A shift spectrum for the native gate set, with affine support pruning."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F

from bqp_experiment_v5 import (binary_kernel, bitlist, cancel_involutions, cone,
                               normalize, phase_gates, signed_components, substitute, toggle)
from parity_sets import basis, find_parities, sliced_sum
from predictive_compiler import Forecast, quadratic_sum
from cancellation_budget import reduce_phase


@dataclass(frozen=True)
class History:
    paths: int
    internal: int
    phase: frozenset
    output: int

    @property
    def shifts(self):
        return self.internal << self.paths.bit_count()


def declare(circuit, output=0):
    """Keep all Hadamard outputs, including the last one on each wire."""
    gates = phase_gates(cone(cancel_involutions(normalize(circuit, output, 0)), output))
    current, phase = {}, set()
    paths = 0
    for name, *qs in gates:
        if name == 'H':
            q, = qs
            new = paths+1
            if q in current:
                toggle(phase, current[q] | new)
            current[q] = new
            paths |= new
        else:
            assert name in ('Z', 'CZ', 'CCZ')
            if all(q in current for q in qs):
                toggle(phase, sum(current[q] for q in qs))
    return History(paths, paths ^ sum(current.values()), frozenset(phase), current.get(output, 0))


def joint(history):
    """Polynomial D_u F(y) + z_o, with shift variables above path variables."""
    h = history.paths.bit_count()
    out = {history.output} if history.output else set()
    for m in history.phase:
        sub = m & history.internal
        a = sub
        while a:
            toggle(out, (m ^ a) | (a << h))
            a = (a-1) & sub
    return frozenset(out)


def coefficient(history, u):
    """One Fourier coefficient. u is a subset of the original internal bits."""
    if u < 0 or u & ~history.internal:
        raise ValueError('invalid history shift')
    p = set()
    active = u << history.paths.bit_count()
    for m in joint(history):
        if not (m & history.shifts & ~active):
            toggle(p, m & history.paths)
    return F(quadratic_sum(history.paths, p), history.paths+1)


def _matrices(paths, p):
    # Packed polar matrices, one for the constant and one per shift variable.
    # Also form the map from shifts to variations in the polar matrix.
    rows, variation = {}, {}
    for m in p:
        edge = m & paths
        if edge.bit_count() != 2:
            continue
        a, b = bitlist(edge)
        u = m ^ edge
        rows[a | u] = rows.get(a | u, 0) ^ b
        rows[b | u] = rows.get(b | u, 0) ^ a
        if u:
            variation[edge] = variation.get(edge, 0) ^ u
    return rows, basis(variation.values())


def _restrict(p, linear, rhs):
    pivot = linear & -linear
    rest = set(bitlist(linear ^ pivot))
    if rhs:
        rest.add(0)
    return substitute(p, pivot, rest)


def _conditions(paths, p, rows):
    """Yield affine equations on shifts necessary for nonzero coefficients."""
    for v in binary_kernel(rows.values(), paths):
        # R(v,u) + R(0,u). For a common radical direction this is affine in u.
        equation = set()
        for m in p:
            a = m & paths
            if a and not a & ~v:
                toggle(equation, m ^ a)
        assert all(b.bit_count() <= 1 for b in equation)
        mask = sum(equation)
        if mask or 0 in equation:
            yield mask, int(0 in equation)


def prune(paths, shifts, poly, stats):
    """Impose common-radical conditions, without averaging over eliminated shifts."""
    p = poly
    while True:
        stats['pruning rounds'] += 1
        rows, variation = _matrices(paths, p)
        equations = {}
        for mask, rhs in _conditions(paths, p, rows):
            while mask:
                pivot = mask & -mask
                if pivot not in equations:
                    equations[pivot] = (mask, rhs)
                    break
                a, b = equations[pivot]
                mask ^= a
                rhs ^= b
            if not mask and rhs:
                stats['empty cells'] += 1
                return None
        if not equations:
            return shifts, p, variation
        for pivot in sorted(equations):
            mask, rhs = equations[pivot]
            assert mask & ~shifts == 0
            p = _restrict(p, mask, rhs)
            shifts ^= pivot
            stats['fixed shifts'] += 1


def _polar_rank(p):
    rows = {}
    for m in p:
        if m.bit_count() == 2:
            a, b = bitlist(m)
            rows[a] = rows.get(a, 0) ^ b
            rows[b] = rows.get(b, 0) ^ a
    return len(basis(rows.values()))


def _pieces(live, q):
    if not live:
        return [(0, frozenset())]
    return [(group, frozenset(x for x in q if x & group))
            for group in sorted(signed_components(q, live), key=lambda x: (x.bit_count(), x))]


def _ratio(parts, width, stats):
    """Small-factor Walsh maxima. Called only on the entire surviving root."""
    bound = F(1)
    for v, q in parts:
        n = v.bit_count()
        if n > width:
            break
        # Reindex the live coordinates, then use the Walsh butterfly.
        transform = [(-1)**sum(y & x == y for y in q)
                     for x in _binary_order(tuple(bitlist(v)))]
        for level in range(n):
            step = 1 << level
            for i in range(0, 1 << n, 2*step):
                for j in range(i, i+step):
                    a, b = transform[j], transform[j+step]
                    transform[j], transform[j+step] = a+b, a-b
        stats['Walsh entries'] += len(transform)
        stats['ratios'] += 1
        bound *= F(abs(transform[0]), max(map(abs, transform)))
    return bound


def _binary_order(bits):
    for label in range(1 << len(bits)):
        yield sum(bits[b.bit_length()-1] for b in bitlist(label))


def solve(circuit, output=0, *, depth=1, nodes=2048, sums=4096, probes=10000, pair=True,
          separate=True, ratio_bits=0):
    """Exact by default. Positive ratio_bits enables an early GAP interval."""
    if type(ratio_bits) is not int or ratio_bits < 0:
        raise ValueError('expected a nonnegative Walsh width')
    for limit in (nodes, sums, probes):
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError('nonnegative integer limits or None required')
    if type(depth) is not int or depth < 0:
        raise ValueError('expected nonnegative parity depth')
    history = declare(circuit, output)
    paths, shifts = history.paths, history.shifts
    h, d = paths.bit_count(), shifts.bit_count()
    todo = [(shifts, joint(history))]
    stats = Counter()
    total = 0
    cells = []

    def stop(reason):
        return dict(label='UNRESOLVED', reason=reason, h=h, d=d, stats=dict(stats))

    while todo:
        if nodes is not None and stats['nodes'] >= nodes:
            return stop('cell cap')
        stats['nodes'] += 1
        result = prune(paths, *todo.pop(), stats)
        if result is None:
            continue
        free, p, variation = result
        m, k = free.bit_count(), len(variation)
        if stats['nodes'] == 1:
            stats['root surviving dimension'] = m
            stats['root variation'] = k
        live = paths | free
        if not k:
            assert not any(x.bit_count() > 2 for x in p)
            if sums is not None and stats['quadratic sums'] >= sums:
                return stop('quadratic sum cap')
            z = quadratic_sum(live, p)
            # Affine cell conservation: the joint polar rank pays for every
            # remaining shift, even if this particular sum happens to be zero.
            joint_rank = _polar_rank(p)
            fiber_rank = _polar_rank(x for x in p if not x & free)
            assert joint_rank >= 2*m and fiber_rank >= m
            assert not z or abs(z) == 1 << (h+m-joint_rank//2)
            cells.append((m, fiber_rank, joint_rank))
            stats['flat cells'] += 1
            stats['quadratic sums'] += 1
        else:
            # An optional joint reduction can mix base bits and shifts.
            # On failure the original shift cell is retained unchanged.
            trial, q, scale = live, p, m
            if pair:
                trial, q, scale = reduce_phase(Forecast(None, h, 0, live, p, (), False))
                if scale is None:
                    stats['joint zeros'] += 1
                    continue
                assert scale <= m
                if stats['nodes'] == 1:
                    stats['joint residual exponent'] = scale
            parts = _pieces(trial, q) if separate or ratio_bits else [(trial, q-{0})]
            if ratio_bits and stats['nodes'] == 1:
                bound = _ratio(parts, ratio_bits, stats)
                if bound < F(1, 3):
                    stats['unread factors'] = len(parts)-stats['ratios']
                    return dict(label='GAP', interval=((1-bound)/2, (1+bound)/2),
                                h=h, d=d, stats=dict(stats), bound=bound)
            if not separate:
                parts = [(trial, q-{0})]
            jobs, price = [], 0
            for v, part in parts:
                report = find_parities(part, min(k, depth), probes=probes)
                stats['parity probes'] += report.stats.get('probes', 0)
                if report.forms is None:
                    break
                price += 1 << len(report.forms)
                jobs.append((v, part, report.forms))
            if len(jobs) == len(parts):
                if sums is not None and stats['quadratic sums']+price > sums:
                    return stop('quadratic sum cap')
                power = h+scale-trial.bit_count()
                assert power >= 0
                z = (-1 if 0 in q else 1) << power
                for v, part, forms in jobs:
                    z *= sliced_sum(v, part, forms)
                    stats['joint cuts'] += len(forms)
                stats['quadratic sums'] += price
            else:
                # Split only on shifts. The two children partition a sum.
                cut = min(variation, key=lambda f: (f.bit_count(), f))
                pivot = cut & -cut
                for rhs in (1, 0):
                    todo.append((free ^ pivot, _restrict(p, cut, rhs)))
                stats['splits'] += 1
                continue
        assert abs(z) <= 1 << h
        if abs(z) == 1 << h:
            # An affine cell reaching unit magnitude forces the original
            # sign to equal it. This is stronger than a per-cell bound.
            stats['pending skipped at saturation'] += len(todo)
            total = z
            break
        total += z
    sign = F(total, 1 << h)
    assert abs(sign) <= 1
    probability = (1-sign)/2
    label = 'NO' if probability <= F(1, 3) else 'YES' if probability >= F(2, 3) else 'GAP'
    return dict(label=label, probability=probability, sign=sign, h=h, d=d,
                stats=dict(stats), cells=cells)


def _condition(gates, output, fixed):
    # Deterministic wires are represented by their known bit, with flips
    # deferred until a gate creates an unknown value on that wire.
    known = {q: 0 for gate in gates for q in gate[1:]}
    known.setdefault(output, 0)
    result = []
    for name, *qs in gates:
        target = qs[-1]
        if name == 'H':
            if target in fixed:
                known[target] = fixed[target]
                continue
            if known.pop(target, 0):
                result.append(('X', target))
            result.append(('H', target))
            continue
        if any(known.get(q) == 0 for q in qs[:-1]):
            continue
        controls = [q for q in qs[:-1] if q not in known]
        if not controls and target in known:
            known[target] ^= 1
        else:
            if known.pop(target, 0):
                result.append(('X', target))
            result.append((('X', 'CX', 'CCX')[len(controls)], *controls, target))
    if output in known:
        return known[output]
    return tuple(result)


def condition(circuit, output=0, *, bits=3, **options):
    """Average certified intervals after fixing fair, read-only control wires."""
    if type(bits) is not int or bits < 0:
        raise ValueError('nonnegative control limit required')
    gates = normalize(circuit, output, 0)
    seen, eligible = set(), {}
    for name, *qs in gates:
        q = qs[-1]
        if name == 'H' and q not in seen:
            eligible[q] = True
        else:
            eligible.pop(q, None)
        seen.update(qs)
    selected = tuple(eligible)[:bits]
    weights = Counter()
    for i in range(1 << len(selected)):
        fixed = {q: (i >> j) & 1 for j, q in enumerate(selected)}
        weights[_condition(gates, output, fixed)] += 1
    lo = hi = F(0)
    reports = []
    for branch, weight in weights.items():
        if type(branch) is int:
            a = b = F(branch)
        else:
            r = solve(branch, output, **options)
            reports.append((weight, r))
            if 'probability' in r:
                a = b = r['probability']
            else:
                a, b = r.get('interval', (F(0), F(1)))
        lo += weight*a
        hi += weight*b
    lo /= 1 << len(selected)
    hi /= 1 << len(selected)
    label = ('NO' if hi <= F(1, 3) else 'YES' if lo >= F(2, 3) else
             'GAP' if lo > F(1, 3) and hi < F(2, 3) else 'UNRESOLVED')
    return dict(label=label, interval=(lo, hi), fixed=selected, reports=reports)
