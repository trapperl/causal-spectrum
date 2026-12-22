"""Deterministic decision by two complementary affine sums in a two-phase layout."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from bqp_experiment_v5 import bitlist
from cancellation_geometry_v9 import value
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import predicate
from cancellation_geometry_v61 import check_phase
from cancellation_geometry_v69 import Certificate


def partition(first, readout, n):
    """Use 2-SAT self-reduction. A positive literal assigns the coordinate to S."""
    rows, cols = [], []

    def clause(a, b):
        rows.extend((a ^ 1, b ^ 1))
        cols.extend((b, a))

    for poly, literal in ((first, 1), (readout, 0)):
        pairs = {pair for m in poly for pair in combinations(bitlist(m), 2)}
        for x,y in pairs:
            clause(2*(x.bit_length()-1)+literal, 2*(y.bit_length()-1)+literal)

    def satisfiable():
        graph = coo_matrix(([1]*len(rows), (rows,cols)), shape=(2*n,2*n), dtype=bool).tocsr()
        _, component = connected_components(graph, directed=True, connection='strong')
        return all(component[2*i] != component[2*i+1] for i in range(n))

    if not satisfiable():
        return None
    separator = 0
    for i in range(n):
        # Try X first. If impossible, force S in the same unit clause.
        literal = 2*i
        clause(literal,literal)
        if not satisfiable():
            rows[-2:] = [literal,literal]
            cols[-2:] = [literal+1,literal+1]
            separator |= 1 << i
    return separator


def affine_parts(poly, affine_mask):
    constant = set()
    by_axis = {}
    for monomial in poly:
        axis = monomial & affine_mask
        if not axis:
            constant.add(monomial)
        else:
            assert axis.bit_count() == 1
            by_axis.setdefault(axis,set()).add(monomial ^ axis)
    return constant, by_axis


def evaluate_vector(polys, point):
    return sum(axis for axis,poly in polys.items() if value(poly,point))


@dataclass
class Pullback:
    n: int
    separator: int
    shift: int
    c: set
    g: dict
    k: set
    h: dict

    def residual(self, a):
        v = evaluate_vector(self.g, a)
        b = a ^ evaluate_vector(self.h, v)
        sign = value(self.c,a) ^ value(self.c,b) ^ value(self.k,v)
        sign ^= (b & self.shift).bit_count() % 2
        mismatch = evaluate_vector(self.g,b) ^ v ^ (self.shift & ~self.separator)
        return sign, mismatch

    def exact(self):
        total = 0
        a = self.separator
        while True:
            sign, mismatch = self.residual(a)
            if not mismatch:
                total += 1 - 2*sign
            if not a:
                break
            a = (a-1) & self.separator
        return Fraction(total, 1 << self.separator.bit_count())


def compile_phases(first, second, n, shift):
    if n < 1 or not 0 <= shift < 1 << n:
        raise ValueError("invalid width or shift")
    check_phase(first,n,3)
    check_phase(second,n,4)
    readout = derivative(second,shift)
    separator = partition(first,readout,n)
    if separator is None:
        raise Unsupported("no complementary coordinate partition")
    c,g = affine_parts(first, ((1 << n)-1) ^ separator)
    k,h = affine_parts(readout, separator)
    return Pullback(n,separator,shift,c,g,k,h)


def remainder(a, b):
    while a and a.bit_length() >= b.bit_length():
        a ^= b << (a.bit_length()-b.bit_length())
    return a


def irreducible(degree):
    """Trial division costs 2^O(degree), within the seed-enumeration bound."""
    for low in range(1, 1 << degree, 2):
        candidate = (1 << degree) | low
        if all(remainder(candidate,d) for j in range(1,degree//2+1)
               for d in range((1 << j)|1, 1 << (j+1), 2)):
            return candidate
    raise AssertionError("missing irreducible polynomial")


def multiply(a,b,modulus):
    out = 0
    while b:
        if b & 1:
            out ^= a
        b >>= 1
        a <<= 1
        if a.bit_length() == modulus.bit_length():
            a ^= modulus
    return out


def small_bias_point(x,y,length,modulus):
    point, power = 0,1
    for i in range(length):
        point |= ((power & y).bit_count() % 2) << i
        power = multiply(power,x,modulus)
    return point


def estimate(compiled, error_bits=3):
    """Return sign mean and its certified error. Use the cheaper uniform sum if possible."""
    if error_bits < 1:
        raise ValueError("positive precision required")
    degree = 12
    field_bits = max(1,(compiled.n-1).bit_length()) + (4+error_bits)*(1 << (degree-1))
    seed_bits = 2*degree*field_bits
    if compiled.separator.bit_count() <= seed_bits:
        return compiled.exact(), Fraction(0)
    modulus = irreducible(field_bits)
    mask = (1 << field_bits)-1
    total = 0
    for seed in range(1 << seed_bits):
        point = 0
        for _ in range(degree):
            x, y = seed & mask, (seed >> field_bits) & mask
            point ^= small_bias_point(x,y,compiled.n,modulus)
            seed >>= 2*field_bits
        sign, mismatch = compiled.residual(point & compiled.separator)
        sign ^= (point & mismatch).bit_count() % 2
        total += 1 - 2*sign
    return Fraction(total,1 << seed_bits), Fraction(1,1 << error_bits)


def solve(gates, output, error_bits=3):
    for data,prefix,m1,middle,m2,measured,flip in phase_blocks(gates,output):
        try:
            first = predicate(data,prefix[len(data):],m1)
            second = predicate(data,middle,m2)
            shift = sum(1 << i for i,w in enumerate(data) if w in measured)
            if not shift:
                return Certificate("constant output", Fraction(int(flip)), Fraction(int(flip)))
            compiled = compile_phases(first,second,len(data),shift)
        except Unsupported:
            continue
        mean, error = estimate(compiled,error_bits)
        p = (1 + (mean if flip else -mean))/2
        return Certificate("complementary affine sums",max(0,p-error/2),min(1,p+error/2))
    raise Unsupported("no supported two-phase layout and complementary coordinate partition")
