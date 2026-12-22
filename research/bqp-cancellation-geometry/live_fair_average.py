"""Marginalize fair inputs as classical gates consume them, retaining independent tables."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from itertools import product
from math import gcd, prod

from bqp_experiment_v5 import bitlist, normalize
from cancellation_geometry_v69 import Certificate
from conditional_agreement import certificate as agreement_bound
from joint_pattern import conjunction_cut
from late_readout import analyze as late_readout, readout_cone


@dataclass(eq=False)
class Block:
    axes: int
    counts: dict


class LiveLaw:
    def __init__(self, fair):
        self.fair = set(fair)
        self.ones = set()
        self.owner = {}
        self.peak = 1

    def remove(self, block):
        for bit in bitlist(block.axes):
            del self.owner[bit]

    def install(self, axes, counts):
        """Extract constants and independent fair bits; retain the other coordinates jointly."""
        for bit in bitlist(axes):
            if all(x & bit for x in counts):
                self.ones.add(bit)
                counts = {x ^ bit:w for x, w in counts.items()}
            elif not any(x & bit for x in counts):
                pass
            elif all(counts.get(x ^ bit) == w for x, w in counts.items()):
                self.fair.add(bit)
                counts = {x:w for x, w in counts.items() if not x & bit}
            else:
                continue
            axes ^= bit
        if axes:
            scale = reduce(gcd, counts.values())
            block = Block(axes, {x:w//scale for x, w in counts.items()})
            for bit in bitlist(axes):
                self.owner[bit] = block

    def retire(self, bits):
        affected = {self.owner[b] for b in bits if b in self.owner}
        self.ones.difference_update(bits)
        self.fair.difference_update(bits)
        mask = sum(bits)
        for block in affected:
            self.remove(block)
            axes = block.axes & ~mask
            if axes:
                counts = Counter()
                for x, w in block.counts.items():
                    counts[x & axes] += w
                self.install(axes, counts)

    def update(self, controls, target, budget):
        if target in self.fair:
            return True
        if any(b not in self.owner and b not in self.fair and b not in self.ones for b in controls):
            return True
        controls = tuple(b for b in controls if b not in self.ones)
        touched = (*controls, target)
        old = {self.owner[b] for b in touched if b in self.owner}
        local_fair = [b for b in touched if b in self.fair]
        size = (1 << len(local_fair))*prod(len(block.counts) for block in old)
        self.peak = max(self.peak, size)
        if size > budget:
            return False

        axes = target | sum(controls)
        rows = []
        for block in old:
            axes |= block.axes
            rows.append(block.counts.items())
            self.remove(block)
        for bit in local_fair:
            rows.append(((0, 1), (bit, 1)))
            self.fair.remove(bit)
        base = target if target in self.ones else 0
        self.ones.discard(target)
        condition = sum(controls)
        following = {}
        for parts in product(*rows):
            x = base + sum(v for v, _ in parts)
            if x & condition == condition:
                x ^= target
            # The local update is a permutation on all touched coordinates.
            following[x] = prod(w for _, w in parts)
        self.install(axes, following)
        return True

    def probability(self, bit):
        if bit in self.fair:
            return Fraction(1, 2)
        if bit not in self.owner:
            return Fraction(int(bit in self.ones))
        counts = self.owner[bit].counts
        return Fraction(sum(w for x, w in counts.items() if x & bit), sum(counts.values()))


def analyze(circuit, output, budget):
    """Return (exact certificate or None, largest local join requested)."""
    if type(budget) is not int or budget < 1:
        raise ValueError('require a positive integer table budget')
    gates = normalize(circuit, output, 0)
    sites = sorted({output} | {q for g in gates for q in g[1:]})
    axis = {q:1 << j for j, q in enumerate(sites)}
    start = 0
    fair = set()
    while start < len(gates) and gates[start][0] == 'H':
        bit = axis[gates[start][1]]
        if bit in fair:
            return None, 0
        fair.add(bit)
        start += 1
    classical = gates[start:]
    last = {}
    for i, g in enumerate(classical):
        if g[0] == 'H':
            return None, 0
        for q in g[1:]:
            last[q] = i

    law = LiveLaw(fair)
    for i, (_, *qs) in enumerate(classical):
        if not law.update(tuple(axis[q] for q in qs[:-1]), axis[qs[-1]], budget):
            return None, law.peak
        law.retire([axis[q] for q in qs if last[q] == i and q != output])
    p = law.probability(axis[output])
    return Certificate('exact live fair-seed average', p, p), law.peak


def move_late_parity(circuit, output):
    """Reschedule a common-controlled XOR tail at the last earlier use of its inputs."""
    gates = normalize(circuit, output, 0)
    end = len(gates)
    while end and gates[end-1] == ('X', output):
        end -= 1
    start = end
    while start and gates[start-1][0] == 'CCX' and gates[start-1][-1] == output:
        start -= 1
    if end-start < 2:
        return None
    shared = set(gates[start][1:3])
    for gate in gates[start+1:end]:
        shared.intersection_update(gate[1:3])
    if not shared:
        return None
    control = min(shared)
    terms = set()
    for _, a, b, _ in gates[start:end]:
        terms.symmetric_difference_update((a if b == control else b,))

    initial = 0
    while initial < start and gates[initial][0] == 'H':
        initial += 1
    if any(g[0] == 'H' for g in gates[initial:start]):
        return None
    # Bucket each tap after its last prefix use, keeping all initial H gates first.
    last = {q:initial for q in terms}
    for i in range(initial, start):
        for q in gates[i][1:]:
            if q in terms:
                last[q] = i+1
    taps = {}
    for q, i in last.items():
        taps.setdefault(i, []).append(q)
    helper = 1 + max(q for gate in gates for q in gate[1:])
    result = gates[:initial]
    for i in range(initial, start+1):
        result.extend(('CX', q, helper) for q in sorted(taps.get(i, ())))
        if i < start:
            result.append(gates[i])
    if terms:
        result.append(('CCX', control, helper, output))
    return result + gates[end:]


def _classical_after_seeds(gates):
    seen = set()
    classical = False
    for gate in gates:
        if gate[0] == 'H':
            if classical or gate[1] in seen:
                return False
            seen.add(gate[1])
        else:
            classical = True
    return True


def factor_bounds(circuit, output, budget):
    prefix, factors, flip = conjunction_cut(circuit, output)
    if len(factors) < 2:
        return None
    # Backward target-only slicing is valid here because the suffix is classical.
    if not _classical_after_seeds(prefix):
        return None
    lower, upper = Fraction(1), Fraction(1)
    for factor in factors:
        sliced, _ = readout_cone(prefix, factor)
        exact, _ = analyze(sliced, factor, budget)
        if exact is None:
            lower -= 1
        else:
            lower -= 1-exact.lower
            upper = min(upper, exact.upper)
    lower = max(Fraction(0), lower)
    if flip:
        lower, upper = 1-upper, 1-lower
    result = Certificate('live marginal bounds on conjunction', lower, upper)
    return result if result.label != 'UNRESOLVED' else None


def xor_bounds(circuit, output, budget):
    """Enclose a final controlled toggle from its two exact, possibly dependent marginals."""
    gates = normalize(circuit, output, 0)
    end = len(gates)
    while end and gates[end-1] == ('X', output):
        end -= 1
    if not end or gates[end-1][-1] != output or gates[end-1][0] not in ('CX', 'CCX'):
        return None
    prefix = gates[:end-1]
    if not _classical_after_seeds(prefix):
        return None
    controls = gates[end-1][1:-1]
    toggle = controls[0]
    event = prefix
    if len(controls) == 2:
        toggle = 1+max(q for gate in gates for q in gate[1:])
        event = prefix + [('CCX', *controls, toggle)]
    probabilities = []
    for part, q in ((prefix, output), (event, toggle)):
        sliced, _ = readout_cone(part, q)
        exact, _ = analyze(sliced, q, budget)
        if exact is None:
            return None
        probabilities.append(exact.lower)
    a, b = probabilities
    lower, upper = abs(a-b), min(a+b, 2-a-b)
    if (len(gates)-end) % 2:
        lower, upper = 1-upper, 1-lower
    cert = Certificate('live marginal bounds on final XOR', lower, upper)
    return cert if cert.label != 'UNRESOLVED' else None


def certificate(circuit, output, budget):
    exact, _ = analyze(circuit, output, budget)
    if exact is not None:
        return exact
    shorter_memory = move_late_parity(circuit, output)
    if shorter_memory is not None:
        exact, _ = analyze(shorter_memory, output, budget)
        if exact is not None:
            return Certificate('live average with an early parity accumulator', exact.lower, exact.upper)
    result = late_readout(circuit, output, budget)
    if result is not None:
        return result.certificate
    return (factor_bounds(circuit, output, budget) or xor_bounds(circuit, output, budget)
            or agreement_bound(circuit, output))
