"""Exact single-output simulation parameterized by a cover of Pauli-axis conflicts."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from bqp_experiment_v5 import anti, bitlist, cone, normalize, parity, word_mul
from cancellation_geometry_v16 import quadratic_gap
from cancellation_geometry_v69 import Certificate

IDENTITY = (0, 0, 1)


def compile_frame(circuit, output, initial=0):
    """Return signed reflection axes and the measured Pauli in the input Clifford frame."""
    gates = cone(normalize(circuit, output, initial), output)
    sites = sorted({output, *(q for gate in gates for q in gate[1:])})
    x = {q: (1 << i, 0, 1) for i, q in enumerate(sites)}
    z = {q: (0, 1 << i, 1) for i, q in enumerate(sites)}
    basis_input = sum(((initial >> q) & 1) << i for i, q in enumerate(sites))
    triples = []
    for name, *wires in gates:
        t = wires[-1]
        if name == 'CCX':
            a, b = wires[:2]
            triples.append((z[a], z[b], x[t]))
        elif name == 'H':
            x[t], z[t] = z[t], x[t]
        elif name == 'X':
            u, v, sign = z[t]
            z[t] = (u, v, -sign)
        else:  # CX
            c = wires[0]
            x[c] = word_mul(x[c], x[t])
            z[t] = word_mul(z[c], z[t])
    measured = z[output]
    # A gate commuting with every generator of the live observable algebra drops out.
    live_words = {measured[:2]}
    retained = []
    for axes in reversed(triples):
        if any(anti(axis, word) for axis in axes for word in live_words):
            retained.append(axes)
            live_words.update(axis[:2] for axis in axes)
    return retained[::-1], measured, basis_input


def conflict_edges(triples):
    return [(i, j) for j, right in enumerate(triples) for i, left in enumerate(triples[:j])
            if any(anti(a, b) for a in left for b in right)]


def bounded_cover(edges, budget):
    if not edges:
        return frozenset()
    if not budget:
        return None
    for vertex in edges[0]:
        rest = [e for e in edges if vertex not in e]
        cover = bounded_cover(rest, budget - 1)
        if cover is not None:
            return cover | {vertex}
    return None


def matching(edges):
    used, found = set(), []
    for a, b in edges:
        if a not in used and b not in used:
            found.append((a, b))
            used.update((a, b))
    return found


class Orbit:
    """Independent basis flips of the commuting core acting on the input string."""
    def __init__(self, triples, initial):
        self.pivots = {}
        self.words = []
        self.initial = initial
        for axes in triples:
            for word in axes:
                rest, coord = self.reduce(word[0])
                if rest:
                    bit = 1 << len(self.words)
                    self.pivots[rest.bit_length()] = (rest, coord ^ bit)
                    self.words.append(word)

    def reduce(self, mask):
        coord = 0
        while mask and mask.bit_length() in self.pivots:
            row, change = self.pivots[mask.bit_length()]
            mask ^= row
            coord ^= change
        return mask, coord

    def action(self, word):
        """In the orbit basis, word = sign X^coord Z^shift, or maps outside."""
        rest, coord = self.reduce(word[0])
        if rest:
            return None
        basis_word = IDENTITY
        for bit in bitlist(coord):
            basis_word = word_mul(basis_word, self.words[bit.bit_length()-1])
        sign = word[2] * basis_word[2] * (-1 if parity((word[1] ^ basis_word[1]) & self.initial) else 1)
        shift = sum(anti(word, gen) << i for i, gen in enumerate(self.words))
        return coord, shift, sign


def expansion(axes):
    """Integer Pauli coefficients, with a shared denominator of four."""
    terms = [IDENTITY]
    for axis in axes:
        terms += [word_mul(w, axis) for w in terms]
    return [(word, 3 if i == 0 else (1 if parity(i) else -1)) for i, word in enumerate(terms)]


@dataclass
class Path:
    coefficient: int
    word: tuple
    offsets: tuple  # Three sign bits per core gate, in time order.


def paths(triples, cover, orbit):
    active = [Path(1, IDENTITY, ())]
    masks = []
    for i, axes in enumerate(triples):
        if i in cover:
            terms = expansion(axes)
            active = [Path(p.coefficient * coeff, word_mul(word, p.word), p.offsets)
                      for p in active for word, coeff in terms]
        else:
            actions = [orbit.action(w) for w in axes]
            masks.append(tuple(coord for coord, _, _ in actions))
            for p in active:
                flags = sum(((sign < 0) ^ anti(w, p.word)) << j
                            for j, (w, (_, _, sign)) in enumerate(zip(axes, actions)))
                p.offsets += (flags,)
    return active, masks


def paired_gap(left, right, measured, orbit, masks):
    x, z, s = left.word
    adjoint = (x, z, -s if parity(x & z) else s)
    middle = word_mul(word_mul(adjoint, measured), right.word)
    action = orbit.action(middle)
    if action is None:
        return 0
    coord, shift, sign = action
    # Fold the left Fourier-label shift into its affine offsets once.
    differences = []
    for axes, a, b in zip(masks, left.offsets, right.offsets):
        a ^= sum(parity(axis & shift) << j for j, axis in enumerate(axes))
        if a != b:
            differences.append((axes, a, b))

    def phase(h):
        v = parity((h ^ shift) & coord)
        for axes, a, b in differences:
            bits = sum(parity(axis & h) << j for j, axis in enumerate(axes))
            v ^= ((bits ^ a) == 7) ^ ((bits ^ b) == 7)
        return v

    # Equal homogeneous cubic parts cancel. Interpolate the remaining quadratic.
    rank = len(orbit.words)
    bits = [1 << i for i in range(rank)]
    constant = phase(0)
    linear = {b: phase(b) ^ constant for b in bits}
    poly = {b for b in bits if linear[b]}
    if constant:
        poly.add(0)
    for a, b in combinations(bits, 2):
        if phase(a | b) ^ constant ^ linear[a] ^ linear[b]:
            poly.add(a | b)
    return sign * quadratic_gap(frozenset(poly), (1 << rank)-1)


def solve(circuit, output=0, initial=0, *, max_defects=None):
    """Exact probability or an abstention. The default search budget is logarithmic."""
    gates = list(circuit)
    if max_defects is None:
        max_defects = (len(gates)+1).bit_length()-1
    if not isinstance(max_defects, int) or max_defects < 0:
        raise ValueError('max_defects must be a nonnegative integer')
    triples, measured, basis_input = compile_frame(gates, output, initial)
    edges = conflict_edges(triples)
    lower = len(matching(edges))
    for k in range(lower, min(max_defects, len(triples))+1):
        cover = bounded_cover(edges, k)
        if cover is not None:
            break
    else:
        return Certificate('Pauli-axis conflict cover exceeds budget', Fraction(0), Fraction(1))
    orbit = Orbit((t for i, t in enumerate(triples) if i not in cover), basis_input)
    branches, masks = paths(triples, cover, orbit)
    # The matrices are real and the measurement symmetric, so off-diagonal pairs agree.
    numerator = 0
    for i, left in enumerate(branches):
        for j in range(i+1):
            right = branches[j]
            numerator += ((1 if i == j else 2) * left.coefficient * right.coefficient
                          * paired_gap(left, right, measured, orbit, masks))
    mean = Fraction(numerator, (16 ** len(cover)) << len(orbit.words))
    p = (1-mean)/2
    assert 0 <= p <= 1
    return Certificate(f'commuting core, {len(cover)} exceptions', p, p)


def decide(circuit, output=0, initial=0, *, max_defects=None):
    """Try the previous support/sector/charge solver, then the conflict-cover solver."""
    from support_reduction import decide as support_decide

    gates = list(circuit)
    previous = support_decide(gates, output, initial)
    if previous.label != 'UNRESOLVED':
        return previous
    result = solve(gates, output, initial, max_defects=max_defects)
    return result if result.label != 'UNRESOLVED' else previous
