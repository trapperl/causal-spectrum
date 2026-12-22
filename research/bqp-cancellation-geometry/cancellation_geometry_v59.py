"""Two cubic phase layers: collect path pairs by the Fourier path difference.

The parameter d is computed, not supplied. An optional cap declines the
exponential evaluation *after* discovering d. All amplitudes use exact integers.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from bqp_experiment_v5 import binary_kernel, bitlist, parity
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v17 import batch_values, contract, packed_tensor, qgap
from cancellation_geometry_v21 import radical
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import predicate


@dataclass(frozen=True)
class Chart:
    origin: int
    free: tuple
    representatives: tuple

    @property
    def d(self):
        return len(self.representatives)


@dataclass(frozen=True)
class Result:
    probability: Fraction
    d: int | None
    quadratic_sums: int


def discover(first, delta, n, shift):
    """Return an affine support split into a kernel and quotient, or None."""
    live = (1 << n)-1
    augmented = 1 << n
    equations = []
    for a in radical(first, live):
        affine = derivative(first,a)
        linear = sum(m for m in affine if m)
        equations.append(linear | (parity(a & shift) << n))

    # Translations preserving the quadratic part of delta constrain the
    # Walsh support. Its constant and linear coefficients remain relevant.
    polar = [0]*n
    for term in delta:
        if term.bit_count()==2:
            x,y = bitlist(term)
            polar[x.bit_length()-1] ^= y
            polar[y.bit_length()-1] ^= x
    for b in binary_kernel(polar,live):
        sign = int(0 in derivative(delta,b))
        equations.append(b | (sign << n))

    kernel = list(binary_kernel(equations,live | augmented))
    origin = next((v for v in kernel if v & augmented),None)
    if origin is None:
        return None
    directions = [v ^ (origin if v & augmented else 0) for v in kernel if v!=origin]

    # Eliminate the image of each difference under t -> third tensor(t,.,.).
    # Apply the same row operations to its preimage to recover zero directions.
    slices = packed_tensor(first,n)
    pivots = {}
    free = []
    for t in directions:
        image = contract(slices,t)
        while image:
            pivot = image.bit_length()-1
            if pivot not in pivots:
                pivots[pivot] = (image,t)
                break
            row, preimage = pivots[pivot]
            image ^= row
            t ^= preimage
        else:
            free.append(t)
    return Chart(origin ^ augmented,tuple(free),tuple(t for _,t in pivots.values()))


def solve_phases(first, second, n, shift, offset=False, max_d=None):
    if n<1 or shift<0 or shift >= 1<<n:
        raise ValueError('invalid data width or readout mask')
    if any(m<0 or m.bit_length()>n or m.bit_count()>3 for f in (first,second) for m in f):
        raise Unsupported('requires two cubic-or-lower phases on the data wires')
    expectation,d,count = signed_overlap(first,derivative(second,shift),n,shift,max_d)
    probability = (1 + (expectation if offset else -expectation))/2
    assert 0<=probability<=1
    return Result(probability,d,count)


def signed_overlap(first,delta,n,shift,max_d=None):
    """Walsh path-pair sum for a cubic first phase and a quadratic frequency weight."""
    chart = discover(first,delta,n,shift)
    if chart is None:
        return Fraction(0),None,0
    if max_d is not None and chart.d > max_d:
        raise Unsupported(f'discovered d={chart.d} exceeds cap {max_d}')

    # Coordinates are x,z,w in the original Walsh expansion; z=x+t.
    joined = set(first) ^ {m << n for m in first} ^ {m << (2*n) for m in delta}
    joined.symmetric_difference_update(b << n for b in bitlist(shift))
    for b in bitlist((1<<n)-1):
        joined.symmetric_difference_update((b | (b << (2*n)), (b << n) | (b << (2*n))))
    axes = [1<<i for i in range(n)]
    basis = [b | (b<<n) for b in axes] + [b<<(2*n) for b in axes] + [a<<n for a in chart.free]
    size = len(basis)
    pairs = list(combinations(range(size),2))
    probes = [0]+basis+[basis[i]^basis[j] for i,j in pairs]
    t = chart.origin
    total = 0
    for step in range(1<<chart.d):
        if step:
            t ^= chart.representatives[(step & -step).bit_length()-1]
        samples = batch_values(joined,[p^(t<<n) for p in probes],3*n)
        constant = samples & 1
        linear = ((samples>>1) ^ (-constant)) & ((1<<size)-1)
        rows = [0]*size
        for index,(i,j) in enumerate(pairs,size+1):
            if ((samples>>index) ^ (linear>>i) ^ (linear>>j) ^ constant) & 1:
                rows[i] |= 1<<j
                rows[j] |= 1<<i
        total += qgap(rows,linear,constant)
    return Fraction(total,1<<(2*n)),chart.d,1<<chart.d


def solve(circuit,output,max_d=None):
    for data, prefix, mark1, middle, mark2, shift, offset in phase_blocks(circuit,output):
        n = len(data)
        mask = sum(1<<i for i,w in enumerate(data) if w in shift)
        try:
            first = predicate(data,prefix[n:],mark1)
            second = predicate(data,middle,mark2)
        except Unsupported:
            continue
        return solve_phases(first,second,n,mask,offset,max_d)
    raise Unsupported('requires a verified two-phase layout and recoverable phases')
