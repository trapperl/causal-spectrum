"""Bound a readout by accumulating exact probabilities of distinct basis strings."""
from dataclasses import asdict
from fractions import Fraction
import json
import sys

from bqp_experiment_v5 import cancel_involutions, normalize, phase_polynomial
from cancellation_geometry_v37_planner import elimination_order
from cancellation_geometry_v50 import core
from cancellation_geometry_v69 import Certificate
from cancellation_geometry_v70 import decide as previous
from cancellation_geometry_v71 import contract, decide as observable, forecast


def amplitude_mass(gates, initial, endpoint):
    order = []
    phase, live, h = phase_polynomial(gates, initial, endpoint, retirement_order=order)
    reduced, active, scale = core(phase, live)
    if not scale:
        return Fraction(0)
    greedy, _ = elimination_order(reduced, active, max_width=active.bit_count())
    plans = [(phase, live, order, 1), (reduced, active, greedy, scale),
             (reduced, active, [x for x in order if x & active], scale)]
    eligible = []
    for poly, mask, seq, multiple in plans:
        entries, width = forecast(poly, mask, seq)
        if entries <= 130_000_000 and width <= 20:
            eligible.append((entries, poly, seq, multiple))
    if not eligible:
        return None
    _, poly, seq, multiple = min(eligible, key=lambda item: item[0])
    signed = multiple * contract(poly, seq, split_at=20)
    mass = Fraction(signed * signed, 1 << h)
    assert 0 <= mass <= 1
    return mass


def push_bits(bits, gates):
    for _, *qs in gates:
        if all(bits & (1 << q) for q in qs[:-1]):
            bits ^= 1 << qs[-1]
    return bits


def terminal_block(gates, suffix, output, initial):
    """A trailing Hadamard layer mixes only the listed strings within a block."""
    block = [initial]
    used = set()
    for gate in reversed(gates):
        if gate[0] != 'H' or gate[1] in used or len(used) == 2:
            break
        bit = 1 << gate[1]
        extended = block + [endpoint ^ bit for endpoint in block]
        labels = {(push_bits(endpoint, suffix) >> output) & 1 for endpoint in extended}
        if len(labels) != 1:
            break
        used.add(gate[1])
        block = extended
    if not used:
        return None
    p = amplitude_mass(gates[:-len(used)], initial, initial)
    if p is None or p <= Fraction(1, 3):
        return None
    bit = (push_bits(initial, suffix) >> output) & 1
    return Certificate(f'Hadamard block ({len(block)})',
                       p if bit else Fraction(0), Fraction(1) if bit else 1 - p)


def witnesses(circuit, output=0, initial=0):
    gates = cancel_involutions(normalize(circuit, output, initial))
    reverse_suffix = []
    while gates and gates[-1][0] != 'H':
        reverse_suffix.append(gates.pop())
    suffix = reverse_suffix[::-1]
    nearby = list(dict.fromkeys(g[1] for g in reversed(gates) if g[0] == 'H'))[:3]
    # Endpoints at the cut map bijectively into final classical strings.
    # Include the literal input after undoing a possible final output flip.
    flip = 1 << output if circuit and tuple(circuit[-1]) == ('X', output) else 0
    candidates = [initial, push_bits(initial ^ flip, reverse_suffix)]
    first_guesses = len(set(candidates))
    candidates.extend(initial ^ (1 << q) for q in nearby)
    candidates.extend(initial ^ (1 << q) ^ (1 << r)
                      for j, q in enumerate(nearby) for r in nearby[:j])
    mass = [Fraction(0), Fraction(0)]
    contributing = [0, 0]
    single = [Fraction(0), Fraction(0)]
    for index, endpoint in enumerate(dict.fromkeys(candidates)):
        if index == first_guesses:
            block = terminal_block(gates, suffix, output, initial)
            if block is not None:
                return block
        p = amplitude_mass(gates, initial, endpoint)
        if p is None or not p:
            continue
        bit = (push_bits(endpoint, suffix) >> output) & 1
        mass[bit] += p
        contributing[bit] += 1
        single[bit] = max(single[bit], p)
        assert sum(mass) <= 1
        cert = Certificate('basis outcomes', mass[1], 1 - mass[0])
        if cert.label != 'UNRESOLVED':
            count = contributing[bit]
            name = 'single outcome' if single[bit] > Fraction(1, 3) else 'pooled outcomes'
            return Certificate(f'{name} ({count})', cert.lower, cert.upper)
    return Certificate('basis outcomes inconclusive', mass[1], 1 - mass[0])


def fallback(circuit, output, initial):
    bound = witnesses(circuit, output, initial)
    if bound.label != 'UNRESOLVED':
        return bound
    other = previous(circuit, output, initial)
    return Certificate(other.method, max(other.lower, bound.lower), min(other.upper, bound.upper))


def decide(circuit, output=0, initial=0):
    return observable(list(circuit), output, initial, fallback=fallback)


if __name__ == '__main__':
    problem = json.load(sys.stdin)
    result = decide(problem['gates'], problem.get('output', 0), problem.get('initial', 0))
    print(json.dumps(dict(label=result.label, **asdict(result)), default=str))
