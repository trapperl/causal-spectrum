"""Cut certificates from the spectrum of the suffix measurement on the prefix."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import isqrt

from bqp_experiment_v5 import BudgetExceeded, bitlist, normalize, parity
from cancellation_geometry_v69 import Certificate
from cancellation_geometry_v75 import step
from transported_charge import compact_gates

IDENTITY = (0, 0)
ZERO = Fraction(0)
ONE = Fraction(1)
THIRD = Fraction(1, 3)


def accumulate(terms, word, delta):
    new = terms.get(word, ZERO) + delta
    if new:
        terms[word] = new
    else:
        terms.pop(word, None)


def retract(terms, mask, bits):
    """Matrix element in known computational-basis inputs on mask."""
    if not mask:
        return terms
    result = {}
    for (x, z), coeff in terms.items():
        if not x & mask:
            sign = -1 if parity(z & mask & bits) else 1
            accumulate(result, (x, z & ~mask), sign * coeff)
    return result


def interfaces(circuit, output=0, initial=0, *, open_inputs=(), term_cap=96):
    """Yield (original cut index, exact sign observable) in reverse order.

    Word masks use sorted active wire labels, including output and open inputs.
    An open input remains free even before its first gate.
    """
    if term_cap < 1:
        raise ValueError('positive term cap required')
    gates = normalize(circuit, output, initial)
    free = set(open_inputs)
    if any(not isinstance(q, int) or q < 0 for q in free):
        raise ValueError('open inputs must be nonnegative wire indices')
    sites = sorted({output, *free, *(q for gate in gates for q in gate[1:])})
    gates = compact_gates(gates, sites)
    bits = sum(((initial >> q) & 1) << i for i, q in enumerate(sites))
    touched = {i for i, q in enumerate(sites) if q in free}
    first = []
    for gate in gates:
        new_sites = set(gate[1:]) - touched
        first.append(sum(1 << q for q in new_sites))
        touched.update(new_sites)
    out = sites.index(output)
    terms = {(0, 1 << out): ONE}
    if out not in touched:
        terms = retract(terms, 1 << out, bits)
    yield len(gates), terms
    for i in reversed(range(len(gates))):
        terms = retract(step(terms, gates[i]), first[i], bits)
        if len(terms) > term_cap:
            raise BudgetExceeded('suffix sign expansion exceeds term cap')
        yield i, terms


def required_wires(effect, wire_labels):
    """Minimal physical subset for exact prediction on arbitrary boundary states.

    wire_labels follows the sorted compact ordering described by interfaces().
    """
    mask = 0
    for (x, z), coeff in effect.items():
        if coeff:
            mask |= x | z
    return tuple(wire_labels[b.bit_length()-1] for b in bitlist(mask))


@dataclass(frozen=True)
class Spectrum:
    diagonal: tuple
    offdiag_squared: tuple  # First entry is zero.

    def beyond(self, threshold, direction):
        """True exactly when every eigenvalue lies strictly on the chosen side."""
        previous, current = ONE, ONE
        for diagonal, beta in zip(self.diagonal, self.offdiag_squared):
            nxt = direction * (diagonal-threshold) * current - beta * previous
            if nxt <= 0:
                return False
            previous, current = current, nxt
        return True

    def certificate(self, cut):
        if len(self.diagonal) == 1:
            p = (1-self.diagonal[0])/2
            return Certificate('constant suffix effect', p, p, cut=cut)
        if len(self.diagonal) == 2:
            a, b = self.diagonal
            delta = (a-b)**2 + 4*self.offdiag_squared[1]
            root = Fraction(isqrt(delta.numerator), isqrt(delta.denominator))
            if root*root == delta:
                return Certificate('suffix spectrum', (2-a-b-root)/4, (2-a-b+root)/4, cut=cut)
        lo, hi = ZERO, ONE
        for direction in (1, -1):
            threshold = -direction * THIRD
            if self.beyond(threshold, direction):
                # Produce an outward rational certificate for a strict inequality.
                margin = Fraction(1, 8)
                while not self.beyond(threshold + direction*margin, direction):
                    margin /= 2
                bound = (1-threshold-direction*margin)/2
                if direction == 1:
                    hi = bound
                else:
                    lo = bound
        return Certificate('suffix spectrum', lo, hi, cut=cut)


def exact_spectrum(effect, term_cap, degree_cap):
    """Rational Lanczos in the Hilbert-Schmidt space, starting from identity."""
    if degree_cap < 1 or term_cap < 1:
        raise ValueError('positive spectral budgets required')
    previous, current = {}, {IDENTITY: ONE}
    old_norm = ONE
    diagonal, offdiag = [], []
    for _ in range(degree_cap):
        norm = sum(c*c for c in current.values())
        product = {}
        for (x, z), a in effect.items():
            for (u, v), b in current.items():
                sign = -1 if parity(z & u) else 1
                accumulate(product, (x ^ u, z ^ v), sign*a*b)
        alpha = sum(c*product.get(word, ZERO) for word, c in current.items()) / norm
        beta = norm/old_norm if previous else ZERO
        diagonal.append(alpha)
        offdiag.append(beta)
        for word, c in current.items():
            accumulate(product, word, -alpha*c)
        for word, c in previous.items():
            accumulate(product, word, -beta*c)
        if not product:
            return Spectrum(tuple(diagonal), tuple(offdiag))
        if len(product) > term_cap:
            return None
        previous, current, old_norm = current, product, norm
    return None


def find_summary(effect, *, keep_cap, tolerance, term_cap=96, degree_cap=12):
    """Find a physical-wire summary with uniform acceptance error < tolerance.

    Returns (kept compact mask, reduced sign observable), or None on failure.
    Search is polynomial for fixed keep_cap and polynomial spectral budgets.
    """
    tolerance = Fraction(tolerance)
    if keep_cap < 0 or tolerance <= 0:
        raise ValueError('nonnegative keep cap and positive tolerance required')
    active = 0
    for x, z in effect:
        active |= x | z
    bits = tuple(bitlist(active))
    for size in range(min(keep_cap, len(bits))+1):
        for subset in combinations(bits, size):
            kept = sum(subset)
            error = {w: c for w, c in effect.items() if (w[0] | w[1]) & ~kept}
            spec = exact_spectrum(error, term_cap, degree_cap)
            if spec is not None and all(spec.beyond(-d*2*tolerance, d) for d in (1, -1)):
                return kept, {w: c for w, c in effect.items() if w not in error}
    return None


def solve(circuit, output=0, initial=0, *, term_cap=96, degree_cap=12):
    """Try every reached cut, including the initial cut if transport fits."""
    if term_cap < 1 or degree_cap < 1:
        raise ValueError('positive budgets required')
    try:
        for cut, terms in interfaces(circuit, output, initial, term_cap=term_cap):
            spec = exact_spectrum(terms, term_cap, degree_cap)
            if spec is not None:
                cert = spec.certificate(cut)
                if cert.label != 'UNRESOLVED':
                    return cert
    except BudgetExceeded:
        pass
    return Certificate('no conclusive suffix spectrum within budget', ZERO, ONE)


def decide(circuit, output=0, initial=0, *, term_cap=96, degree_cap=12):
    from commuting_core import decide as previous

    gates = list(circuit)
    cert = solve(gates, output, initial, term_cap=term_cap, degree_cap=degree_cap)
    return cert if cert.label != 'UNRESOLVED' else previous(gates, output, initial)
