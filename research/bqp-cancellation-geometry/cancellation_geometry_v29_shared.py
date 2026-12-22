"""Shared quadratic elimination over blocks of neighboring parity cosets.

Within a Gray block, every polar update vanishes on a fixed common kernel.
Eliminate pairs inside that kernel once. Its remaining radical contributes
linear conditions on the boundary variables plus a power-of-two factor.
The changing quadratic signed sum then lives only on the free boundary.
"""
from collections import Counter
from random import Random

from bqp_experiment_v5 import binary_kernel
from cancellation_geometry_v17 import complement, qgap, rows


def parity(x):
    return x.bit_count() & 1


def linear_combination(images, bits):
    result = 0
    while bits:
        low = bits & -bits
        result ^= images[low.bit_length()-1]
        bits ^= low
    return result


def pair_normal_form(kernel, boundary, matrix_rows):
    """Basis ordered by bulk pairs, invisible radical, and matched / free boundary."""
    def labeled(v):
        return v, linear_combination(matrix_rows, v)

    def add(a, b):
        return a[0] ^ b[0], a[1] ^ b[1]

    def interacts(a, b):
        return parity(a[1] & b[0])

    def orthogonal(v, first, second):
        x, y = interacts(v, first), interacts(v, second)
        if x:
            v = add(v, second)
        if y:
            v = add(v, first)
        return v

    bulk = list(map(labeled, kernel))
    edge = list(map(labeled, boundary))
    pairs, radical = [], []
    # A bulk vector radical against all remaining bulk is orthogonal to
    # subsequent bulk pivots, so it may be put aside until boundary matching.
    while bulk:
        first = bulk.pop()
        j = next((i for i,v in enumerate(bulk) if interacts(first,v)), None)
        if j is None:
            radical.append(first)
            continue
        second = bulk.pop(j)
        pairs.extend((first[0], second[0]))
        bulk = [orthogonal(v,first,second) for v in bulk]
        edge = [orthogonal(v,first,second) for v in edge]

    free, multipliers, fixed = [], [], []
    while radical:
        first = radical.pop()
        j = next((i for i,v in enumerate(edge) if interacts(first,v)), None)
        if j is None:
            free.append(first[0])
            continue
        second = edge.pop(j)
        multipliers.append(first[0])
        fixed.append(second[0])
        radical = [add(v,first) if interacts(v,second) else v for v in radical]
        edge = [add(v,second) if interacts(v,first) else v for v in edge]

    basis = pairs + free + multipliers + fixed + [v[0] for v in edge]
    return basis, len(pairs)//2, len(free), len(fixed), len(edge)


def phase_at(matrix_rows, vector):
    sign = 0
    while vector:
        low = vector & -vector
        vector ^= low
        sign ^= parity(matrix_rows[low.bit_length()-1] & vector)
    return sign


def transform_coefficients(matrix_rows, basis, boundary):
    """The pure quadratic ANF can gain linear terms in a new basis."""
    diagonal = sum(phase_at(matrix_rows,v) << i for i,v in enumerate(basis))
    tail = 0
    size = len(boundary)
    for i,v in enumerate(boundary):
        cov = linear_combination(matrix_rows,v)
        row = sum(parity(cov & w) << j for j,w in enumerate(boundary))
        tail |= row << (i*size)
    return diagonal, tail


def projection_tables(basis):
    # A small table for each nibble converts each fresh global linear term.
    tables = []
    for i in range(0,len(basis),4):
        table = [0]
        for j in range(i,min(i+4,len(basis))):
            image = sum(((v >> j)&1) << k for k,v in enumerate(basis))
            table += [z^image for z in table]
        tables.append(table)
    return tables


class SharedBlock:
    def __init__(self, packed, d, kernel, boundary, fast_rows):
        rr = rows(packed,d)
        basis, pairs, free, fixed, active = pair_normal_form(kernel,boundary,rr)
        self.free_mask = ((1 << free)-1) << (2*pairs)
        self.multiplier_offset = 2*pairs + free
        self.fixed_mask = (1 << fixed)-1
        self.boundary_offset = self.multiplier_offset + fixed
        self.fixed = fixed
        self.active = active
        self.size = fixed + active
        self.even = ((1 << (2*pairs))-1)//3
        self.scale = 1 << (pairs+free+fixed)
        self.tables = projection_tables(basis)
        edge = basis[self.boundary_offset:]
        self.diagonal, self.tail = transform_coefficients(rr,basis,edge)
        self.changes = [transform_coefficients(delta,basis,edge) for delta in fast_rows]

    def flip(self, bit):
        linear, matrix = self.changes[bit]
        self.diagonal ^= linear
        self.tail ^= matrix

    def gap(self, linear, sign):
        coeff = self.diagonal
        for table in self.tables:
            coeff ^= table[linear & 15]
            linear >>= 4
        if coeff & self.free_mask:
            return 0
        sign ^= parity(coeff & (coeff >> 1) & self.even)
        fixed = (coeff >> self.multiplier_offset) & self.fixed_mask
        boundary_l = coeff >> self.boundary_offset
        sign ^= parity(fixed & boundary_l)
        linear_u = boundary_l >> self.fixed
        tail, width = self.tail, self.size
        remain = fixed
        while remain:
            low = remain & -remain
            remain ^= low
            row = tail >> ((low.bit_length()-1)*width)
            sign ^= parity(row & remain)
            linear_u ^= (row >> self.fixed) & ((1 << self.active)-1)
        if not self.active:
            return -self.scale if sign else self.scale
        mask = (1 << self.active)-1
        inner = tail >> (self.fixed*width + self.fixed)
        rr = [(inner >> (j*width)) & mask for j in range(self.active)]
        return self.scale * qgap(rr,linear_u,sign)


def shared_sum(plan, h=8, comparison=None, profile=None):
    """Group 2^h consecutive Gray cosets and eliminate their shared bulk."""
    h = min(max(0,h),plan.k)
    fast = [rows(delta,plan.d) for delta in plan.matrix_deltas[:h]]
    kernel = list(binary_kernel([row for rr in fast for row in rr], (1 << plan.d)-1))
    boundary = complement(kernel,plan.d)
    matrix, total = plan.initial_matrix, 0
    active_counts = Counter() if profile is not None else None
    for step, (bit, linear, sign) in enumerate(plan.walk()):
        if bit is not None:
            matrix ^= plan.matrix_deltas[bit]
        if bit is None or bit >= h:
            block = SharedBlock(matrix,plan.d,kernel,boundary,fast)
            if active_counts is not None:
                active_counts[block.active] += 1
        else:
            block.flip(bit)
        value = block.gap(linear, sign)
        if comparison is not None and value != comparison[step]:
            raise AssertionError(f"Per-coset mismatch at Gray step {step}")
        total += value
    if profile is not None:
        profile.update(kernel_dimension=len(kernel), active_dimension_histogram=dict(active_counts))
    return total


def tests():
    """Check every individual signed gap including zero and negative cases."""
    rng=Random(2907)
    checked=0
    signs=set()
    for d in range(0,10):
        mask=(1<<d)-1
        def random_alternating():
            result = [0]*d
            for i in range(d):
                for j in range(i):
                    if rng.randrange(2):
                        result[i] ^= 1<<j
                        result[j] ^= 1<<i
            return sum(row<<(i*d) for i,row in enumerate(result))
        for h in range(4):
            base=random_alternating()
            updates=[]
            for _ in range(h):
                u,v=rng.randrange(1<<d),rng.randrange(1<<d)
                updates.append(sum(((u if (v>>i)&1 else 0) ^ (v if (u>>i)&1 else 0))<<(i*d) for i in range(d)))
            fast=[rows(x,d) for x in updates]
            K=list(binary_kernel([y for r in fast for y in r],mask))
            block=SharedBlock(base,d,K,complement(K,d),fast)
            for t in range(1<<h):
                if t:
                    i=(t&-t).bit_length()-1
                    base ^= updates[i]
                    block.flip(i)
                for _ in range(8):
                    linear,constant=rng.randrange(1<<d),rng.randrange(2)
                    answer=block.gap(linear,constant)
                    direct=sum((-1)**(phase_at(rows(base,d),x)^parity(linear & x)^constant) for x in range(1<<d))
                    assert answer==direct,(d,h,t,linear,constant,answer,direct)
                    signs.add((answer>0)-(answer<0));checked+=1
    assert signs=={-1,0,1}
    print('Direct per-coset comparisons passed:',checked,flush=True)


if __name__=='__main__':
    tests()
