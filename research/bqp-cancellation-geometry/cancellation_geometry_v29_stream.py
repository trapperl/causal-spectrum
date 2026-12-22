"""Compile cubic Boolean phases into a stream of quadratic restrictions."""
from dataclasses import dataclass
from random import Random

from bqp_experiment_v5 import bitlist, substitute
from cancellation_geometry_v17 import matrix_rank, qgap, rows
from cancellation_geometry_v21 import echelon


@dataclass(frozen=True)
class QuadraticStream:
    """Symmetric matrices use row-major d-by-d bits with zero diagonal.

    inner_basis gives the columns for quadratic variables, outer_axes the
    columns for outer variables, both in the original ambient coordinates.
    The outer columns are ordered so the smallest-rank matrix changes occur
    most frequently under reflected binary Gray enumeration.
    """
    d: int
    k: int
    inner_basis: tuple
    outer_axes: tuple
    initial_matrix: int
    matrix_deltas: tuple
    ranks: tuple
    initial_linear: int
    initial_constant: int
    # Low bit is constant, higher bits encode the vector of linear terms.
    unconditional: tuple
    conditional: tuple

    def walk(self):
        """Yield (flipped bit index, absolute linear vector, absolute constant).

        The initial element has flipped bit None. From then on xor the packed
        matrix with matrix_deltas[flipped_bit] to get the current polar matrix.
        """
        word = (self.initial_linear << 1) | self.initial_constant
        yield None, self.initial_linear, self.initial_constant
        assignment = 0
        for step in range(1, 1 << self.k):
            flip = step & -step
            index = flip.bit_length() - 1
            word ^= self.unconditional[index]
            for required, coefficient in self.conditional[index]:
                if assignment & required == required:
                    word ^= coefficient
            assignment ^= flip
            yield index, word >> 1, word & 1


def compile_stream(phase, n, space):
    """Use the Round 28 subspace chart and compile its exact Gray differences."""
    if n < 0:
        raise ValueError("negative ambient dimension")
    ambient = (1 << n) - 1
    phase = frozenset(phase)
    space = tuple(space)
    if any(m < 0 or m & ~ambient or m.bit_count() > 3 for m in phase):
        raise ValueError("phase must be cubic or lower, in the specified dimension")
    if any(w <= 0 or w & ~ambient for w in space):
        raise ValueError("invalid subspace vector")
    pivots = echelon(space)
    if len(pivots) != len(space):
        raise ValueError("subspace basis must be independent")
    inner = sum(pivots)
    outside = ambient ^ inner
    outer_axes = list(bitlist(outside))
    for axis in outer_axes:
        replacement = {axis} | {p for p, w in pivots.items() if axis & w}
        if len(replacement) > 1:
            phase = substitute(phase, axis, replacement)
    inner_axes = list(bitlist(inner))
    inner_basis = tuple(pivots[p] for p in inner_axes)
    inner_index = {p: i for i, p in enumerate(inner_axes)}
    d, k = len(inner_axes), len(outer_axes)

    # Quadratic coefficients depend affinely on the outer variables.
    matrices = {axis: 0 for axis in [0] + outer_axes}
    lower = {}
    for term in phase:
        outer = term & outside
        indices = [inner_index[p] for p in bitlist(term & inner)]
        if len(indices) == 2:
            i, j = indices
            matrices[outer] ^= (1 << (i*d+j)) | (1 << (j*d+i))
        elif len(indices) < 2:
            word = (2 << indices[0]) if indices else 1
            lower[outer] = lower.get(outer, 0) ^ word
        else:
            raise ValueError("subspace restriction contains a cubic term")
    rank_by_axis = {axis: matrix_rank(matrices[axis], d) for axis in outer_axes}
    outer_axes.sort(key=lambda axis: (rank_by_axis[axis], axis))
    outer_index = {axis: i for i, axis in enumerate(outer_axes)}
    # For an outer monomial containing the flipped bit, its finite difference
    # is the product of all its OTHER bits, independent of the bit being flipped.
    singletons = tuple(lower.get(axis, 0) for axis in outer_axes)
    conditional = [[] for _ in outer_axes]
    for outer, word in lower.items():
        if not word or outer.bit_count() < 2:
            continue
        selector = sum(1 << outer_index[p] for p in bitlist(outer))
        for bit in bitlist(selector):
            conditional[bit.bit_length()-1].append((selector ^ bit, word))
    initial = lower.get(0, 0)
    return QuadraticStream(d, k, inner_basis, tuple(outer_axes), matrices[0],
                           tuple(matrices[a] for a in outer_axes),
                           tuple(rank_by_axis[a] for a in outer_axes),
                           initial >> 1, initial & 1, singletons,
                           tuple(tuple(terms) for terms in conditional))


def tests():
    from cancellation_geometry_v24 import value, monomials
    from cancellation_geometry_v28 import NullSpaceSearch
    rng = Random(29014)
    point_checks = 0
    gauss_sums = 0
    cases = 0
    for n in range(10):
        axes = list(bitlist((1 << n)-1))
        for test in range(9):
            if test == 0:
                F = frozenset(m for m in monomials((1 << n)-1, 2) if rng.random()<.4)
                W = axes
            else:
                F = frozenset(m for m in monomials((1 << n)-1, 3) if rng.random()<.3)
                search = NullSpaceSearch(F, n)
                pool = list(range(1, 1<<n))
                rng.shuffle(pool)
                W = search.greedy_pool(pool) if test != 1 else []
            plan = compile_stream(F, n, W)
            matrix = plan.initial_matrix
            offset = 0
            full_gap = 0
            for j, (i, linear, c) in enumerate(plan.walk()):
                if i is not None:
                    matrix ^= plan.matrix_deltas[i]
                    offset ^= plan.outer_axes[i]
                restricted_sum = 0
                for x in range(1 << plan.d):
                    original = offset
                    bit_value = c ^ ((linear & x).bit_count() & 1)
                    for b in bitlist(x):
                        h = b.bit_length()-1
                        original ^= plan.inner_basis[h]
                        bit_value ^= ((matrix >> (h*plan.d)) & x & (b-1)).bit_count() & 1
                    assert bit_value == value(F, original)
                    restricted_sum += (-1)**bit_value
                    point_checks += 1
                assert qgap(rows(matrix, plan.d), linear, c) == restricted_sum
                full_gap += restricted_sum
                gauss_sums += 1
            assert j+1 == 1 << plan.k
            assert full_gap == sum((-1)**value(F,x) for x in range(1<<n))
            cases += 1
    print(f"PASS {cases} phases, {point_checks} pointwise Gray-chart checks, "
          f"{gauss_sums} individual Gauss sums", flush=True)


if __name__ == "__main__":
    tests()
