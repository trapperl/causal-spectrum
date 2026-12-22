"""Certify promise decisions by adding exact masses of selected final basis strings."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import cone, normalize
from cancellation_geometry_v69 import Certificate
from pauli_block_join import decide as previous_decide, solve as block_solve
from reachable_readout import Analysis


def evolve(state, gate):
    name, target, controls = gate
    if name != 'H':
        return {x ^ target if x & controls == controls else x: a for x, a in state.items()}
    following = defaultdict(int)
    for x, a in state.items():
        following[x & ~target] += a
        following[x | target] += -a if x & target else a
    return {x: a for x, a in following.items() if a}


@dataclass(frozen=True)
class Row:
    # Amplitude numerator is positive minus negative, in the unnormalized H convention.
    label: int
    positive: int
    negative: int
    reverse_peak: int


@dataclass
class Report:
    certificate: Certificate
    sites: tuple
    cut: int
    prefix_peak: int
    norm: int
    rows: tuple
    attempted: int


def analyze(circuit, output=0, initial=0, *, cap=32):
    if type(cap) is not int or cap < 1:
        raise ValueError('positive integer support cap required')
    gates = cone(normalize(circuit, output, initial), output)
    sites = tuple(sorted({output, *(q for g in gates for q in g[1:])}))
    masks = {q: 1 << i for i, q in enumerate(sites)}
    out = masks[output]
    start = sum(mask for q, mask in masks.items() if (initial >> q) & 1)
    ops = [(g[0], masks[g[-1]], sum(masks[q] for q in g[1:-1])) for g in gates]
    norm = 1 << sum(name == 'H' for name, _, _ in ops)
    prefix = {start: 1}
    peak, cut = 1, 0
    for op in ops:
        following = evolve(prefix, op)
        if len(following) > cap:
            break
        prefix = following
        peak = max(peak, len(prefix))
        cut += 1

    if cut == len(ops):
        mass = sum(a*a for x, a in prefix.items() if x & out)
        p = Fraction(mass, norm)
        cert = Certificate('exact sparse prefix', p, p, cut=cut)
        return Report(cert, sites, cut, peak, norm, (), 0)

    # This truncated ket only proposes strings. Its coefficients never enter a bound.
    suffix = ops[cut:]
    trial = prefix
    for op in suffix:
        trial = evolve(trial, op)
        if len(trial) > cap:
            trial = dict(sorted(trial.items(), key=lambda item: (-abs(item[1]), item[0]))[:cap])
    candidates = sorted({0, out, *trial})
    rows = []
    mass = [0, 0]
    for label in candidates:
        bra = {label: 1}
        reverse_peak = 1
        for op in reversed(suffix):
            bra = evolve(bra, op)
            if len(bra) > cap:
                break
            reverse_peak = max(reverse_peak, len(bra))
        else:
            positive = negative = 0
            for x, a in bra.items():
                term = a * prefix.get(x, 0)
                if term >= 0:
                    positive += term
                else:
                    negative -= term
            rows.append(Row(label, positive, negative, reverse_peak))
            mass[bool(label & out)] += (positive-negative)**2
    cert = Certificate('exact selected outcome overlaps', Fraction(mass[1], norm),
                       1-Fraction(mass[0], norm), cut=cut)
    return Report(cert, sites, cut, peak, norm, tuple(rows), len(candidates))


def solve(circuit, output=0, initial=0, *, cap=32):
    return analyze(circuit, output, initial, cap=cap).certificate


def intersection(left, right):
    if left.lower >= right.lower and left.upper <= right.upper:
        return left
    if right.lower >= left.lower and right.upper <= left.upper:
        return right
    return Certificate(left.method+' / '+right.method, max(left.lower, right.lower),
                       min(left.upper, right.upper))


def decide(circuit, output=0, initial=0, *, cap=32):
    """Run both new and existing certificates on exactly recovered prefix questions."""
    gates = list(circuit)
    direct = solve(gates, output, initial, cap=cap)
    if direct.label != 'UNRESOLVED':
        return direct

    def prefix_solver(prefix, wire, bits):
        selected = solve(prefix, wire, bits, cap=cap)
        if selected.label != 'UNRESOLVED':
            return selected
        return intersection(selected, block_solve(prefix, wire, bits))

    recovered = Analysis(gates, output, initial).decide(fallback=prefix_solver)
    best = intersection(direct, recovered)
    if best.label != 'UNRESOLVED':
        return best
    return intersection(best, previous_decide(gates, output, initial))
