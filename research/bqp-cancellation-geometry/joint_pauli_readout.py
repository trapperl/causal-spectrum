"""Follow a bounded-degree sign in gate-discovered, commuting joint Pauli coordinates."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import (
    anti, binary_kernel, bitlist, global_bits, known_value, local_bits, local_rotation,
    normalize, parity, prefix_symmetries, substitute, word_mul,
)
from cancellation_geometry_v9 import mul
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v21 import echelon
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v69 import Certificate
from local_basis_readout import decide as previous_decide
from quadratic_sector import chart, reduce_sector
from transported_charge import compact_gates

IDENTITY = (0, 0, 1)


def combine(vectors, mask):
    value = 0
    for bit in bitlist(mask):
        value ^= vectors[bit.bit_length()-1]
    return value


def product_word(words, mask):
    value = IDENTITY
    for bit in bitlist(mask):
        value = word_mul(value, words[bit.bit_length()-1])
    return value


def degree(poly):
    return max((m.bit_count() for m in poly), default=0)


def periods(poly, rank):
    """Compute all exact translation periods by peeling derivative degrees."""
    directions = [1 << i for i in range(rank)]
    for order in reversed(range(degree(poly))):
        constraints = defaultdict(int)
        for j, direction in enumerate(directions):
            for m in derivative(poly, direction):
                if m.bit_count() == order:
                    constraints[m] |= 1 << j
        if constraints:
            kernel = binary_kernel(constraints.values(), (1 << len(directions))-1)
            directions = [combine(directions, k) for k in kernel]
    return directions


@dataclass(frozen=True)
class Readout:
    axes: tuple   # Independent, signed, commuting Hermitian words s X^x Z^z.
    poly: frozenset

    def minimal(self):
        rank = len(self.axes)
        invisible = periods(self.poly, rank)
        if not invisible:
            return self
        covectors = echelon(binary_kernel(invisible, (1 << rank)-1))
        pivots = sorted(covectors)
        words = tuple(product_word(self.axes, covectors[p]) for p in pivots)
        live = sum(pivots)
        labels = {p: 1 << i for i,p in enumerate(pivots)}
        # Use the section with all nonpivot input bits zero.
        f = frozenset(sum(labels[b] for b in bitlist(m)) for m in self.poly if not m & ~live)
        return Readout(words, f)


class BinarySpan:
    def __init__(self):
        self.pivots = {}

    def reduce(self, word):
        combination = 0
        while word:
            pivot = word.bit_length()-1
            if pivot not in self.pivots:
                break
            vector, used = self.pivots[pivot]
            word ^= vector
            combination ^= used
        return word, combination

    def insert(self, word, label):
        rest, used = self.reduce(word)
        if rest:
            self.pivots[rest.bit_length()-1] = rest, used ^ label
        return rest, used


def syndrome(word, axes):
    return sum(anti(word, a) << i for i,a in enumerate(axes))


def pull(readout, gate, n):
    """Return the exact pre-gate readout, or None at an unsupported syndrome rank."""
    name, *sites = gate
    axes, f = readout.axes, readout.poly
    if name != 'CCX':
        mask = sum(1 << q for q in sites)
        moved = []
        for x,z,sign in axes:
            _, terms = local_rotation(name, local_bits(x,sites), local_bits(z,sites), len(sites))
            (u,v,coef), = terms
            moved.append(((x & ~mask) | global_bits(u,sites), (z & ~mask) | global_bits(v,sites), sign*coef))
        return Readout(tuple(moved), f)
    a,b,t = sites
    triple = ((0,1 << a,1), (0,1 << b,1), (1 << t,0,1))
    syndromes = [syndrome(g,axes) for g in triple]
    shifts = set(syndromes)-{0}
    if not shifts:
        return readout
    if len(shifts) > 1:
        return None
    shift, = shifts
    # The kernel is a plane in the three gate axes. Its two eigenvalues decide
    # whether conjugation flips the readout labels by 'shift'.
    gate_row = sum(int(bool(s)) << i for i,s in enumerate(syndromes))
    words = list(axes)
    span = BinarySpan()
    for i,(x,z,_) in enumerate(words):
        span.insert((x << n) | z, 1 << i)
    guard = frozenset({0})  # Boolean constant one.
    for h in binary_kernel([gate_row],7):
        word = product_word(triple,h)
        bit = 1 << len(words)
        rest, label = span.insert((word[0] << n) | word[1], bit)
        if rest:
            words.append(word)
            label = bit
        relative_sign = product_word(words,label)[2] * word[2]
        flag = set(bitlist(label))
        if 1 ^ parity(h) ^ (relative_sign < 0):
            flag.add(0)
        guard = mul(guard, flag)
    return Readout(tuple(words), f ^ mul(guard, derivative(f,shift))).minimal()


def prefix_data(axes, stabilizers, n):
    """Fixed eigenvalue parities and equiprobable shifts in the joint labels."""
    span = BinarySpan()
    for _,(x,z,_) in stabilizers:
        span.insert((x << n) | z, 0)
    equations = []
    for i,(x,z,_) in enumerate(axes):
        bit = 1 << i
        rest, used = span.insert((x << n) | z, bit)
        if not rest:
            mask = used ^ bit
            u,v,sign = product_word(axes,mask)
            eigenvalue = known_value(u,v,stabilizers,n)
            assert eigenvalue in (-1,1)
            equations.append((mask,int(sign*eigenvalue < 0)))
    shifts = tuple(echelon(syndrome(s,axes) for _,s in stabilizers).values())
    return affine_space(equations,len(axes))[2], shifts


def solve(circuit, output=0, initial=0, *, max_degree=3, exact=False):
    """Try raw and prefix-conditioned backward sweeps. Return a sound interval."""
    if not isinstance(max_degree,int) or max_degree < 1:
        raise ValueError('positive integer degree required')
    gates = normalize(circuit,output,initial)
    sites = sorted({output, *(q for g in gates for q in g[1:])})
    gates = compact_gates(gates,sites)
    out = sites.index(output)
    bits = sum(((initial >> q)&1) << i for i,q in enumerate(sites))
    history,n,_ = prefix_symmetries(gates,out,bits)
    root = Readout(((0,1 << out,1),),frozenset({1}))
    best = Certificate('no decisive joint Pauli readout',Fraction(0),Fraction(1))
    for use_prefix in (True,False):
        readout = root
        for i in range(len(gates),-1,-1):
            equations, shifts = prefix_data(readout.axes,history[i],n)
            f = readout.poly
            for bit, replacement in chart(equations).items():
                f = substitute(f,bit,replacement)
            if degree(f) <= 2:
                abstract = [(0,(0,mask,(-1)**rhs)) for mask,rhs in equations]
                abstract += [(0,(s,0,1)) for s in shifts]
                lo,hi = reduce_sector(f,abstract,len(readout.axes)).bounds()
                if lo > best.lower or hi < best.upper:
                    best = Certificate('joint Pauli sector',max(lo,best.lower),min(hi,best.upper),cut=i)
                if best.lower == best.upper or (not exact and best.label != 'UNRESOLVED'):
                    return best
            if use_prefix and equations:
                readout = Readout(readout.axes,frozenset(f)).minimal()
            if not i or degree(readout.poly) > max_degree:
                break
            readout = pull(readout,gates[i-1],n)
            if readout is None:
                break
    return best


def decide(circuit, output=0, initial=0, *, max_degree=3):
    gates = list(circuit)
    cert = solve(gates,output,initial,max_degree=max_degree)
    if cert.label != 'UNRESOLVED':
        return cert
    other = previous_decide(gates,output,initial)
    return Certificate(other.method,max(cert.lower,other.lower),min(cert.upper,other.upper),cut=other.cut)
