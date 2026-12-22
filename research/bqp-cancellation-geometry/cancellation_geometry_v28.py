"""Partial recovery for circuit-derived cubic phases. Run tests or bench."""
from functools import lru_cache
from itertools import combinations
from random import Random
from cancellation_geometry_v6 import exact_from_residues
from time import perf_counter

from bqp_experiment_v5 import bitlist, binary_kernel, substitute
from cancellation_geometry_v17 import packed_tensor, contract, rows, insert, qgap, matrix_rank
from cancellation_geometry_v21 import echelon
from cancellation_geometry_v27 import apply, low_directions, cubic_null
from cancellation_geometry_v28_cover import coordinate_cover
from cancellation_geometry_v28_cases import circuit_cases


class NullSpaceSearch:
    """A basis W is admissible when T vanishes on triples from W."""
    def __init__(self, phase, n):
        self.n = n
        self.mask = (1 << n) - 1
        self.tensor = packed_tensor(phase, n)
        self.slice = lru_cache(maxsize=2048)(
            lambda a: rows(contract(self.tensor, a), n))
        self.bracket = lru_cache(maxsize=65536)(
            lambda a, b: apply(self.slice(a), b))
        self.calls = 0

    def certify(self, space):
        return (len(echelon(space)) == len(space)
                and cubic_null(self.tensor, space, self.n))

    def greedy_pool(self, pool):
        independent, constraints, space = {}, {}, []
        for a in pool:
            if any((a & row).bit_count() % 2 for row in constraints.values()):
                continue
            if insert(independent, a):
                for b in space:
                    insert(constraints, self.bracket(a, b))
                space.append(a)
        return space

    def extend(self, space):
        """Admissible new vectors lie in the kernel of all pair brackets."""
        self.calls += 1
        space = list(space)
        constraints = {}
        for a, b in combinations(space, 2):
            insert(constraints, self.bracket(a, b))
        while True:
            occupied = {}
            for a in space:
                insert(occupied, a)
            outside = [a for a in binary_kernel(constraints.values(), self.mask)
                       if insert(occupied, a)]
            if not outside:
                return space
            candidates = outside + [a ^ b for a, b in combinations(outside[:10], 2)]
            def cost(a):
                expanded = constraints.copy()
                for b in space:
                    insert(expanded, self.bracket(a, b))
                return len(expanded), a.bit_count(), a
            best = min(candidates, key=cost)
            for b in space:
                insert(constraints, self.bracket(best, b))
            space.append(best)

    def discover(self, cover, seed=2801):
        axes = list(bitlist(self.mask))
        coord = [a for a in axes if not a & cover]
        found, _ = low_directions(self.tensor, self.n, draws=64, seed=seed)
        ranks = {a: matrix_rank(contract(self.tensor, a), self.n) for a in found}
        pool = sorted(found, key=lambda a: (ranks[a], a.bit_count(), a))
        selected = self.extend(self.greedy_pool(pool + axes))
        starts = [self.extend(coord), selected]
        rng = Random(seed)
        # Tie orders and exchange budgets fixed across development and fresh cases.
        for _ in range(3):
            rng.shuffle(pool)
            ordered = sorted(pool, key=ranks.get)
            starts.append(self.extend(self.greedy_pool(ordered + axes)))
        best = max(starts, key=len)
        for _ in range(3):
            base = best
            drops = [(i,) for i in range(len(base))]
            pairs = list(combinations(range(len(base)), 2))
            drops += rng.sample(pairs, min(32, len(pairs)))
            for drop in drops:
                proposal = self.extend([a for i, a in enumerate(base) if i not in drop])
                if len(proposal) > len(best):
                    best = proposal
                    break
            if len(best) == len(base):
                break
        assert self.certify(best)
        return best, self.n-len(selected)


def coset_sum(phase, n, space):
    """Expose the subspace, then sum exact quadratic Gauss sums on its cosets."""
    pivots = echelon(space)
    inside = sum(pivots)
    outside = ((1 << n) - 1) ^ inside
    for b in bitlist(outside):
        replacement = {b} | {p for p, w in pivots.items() if b & w}
        if len(replacement) > 1:
            phase = substitute(phase, b, replacement)
    inner_index = {p:i for i,p in enumerate(bitlist(inside))}
    outer_index = {p:i for i,p in enumerate(bitlist(outside))}
    d, k = len(inner_index), len(outer_index)
    # Each exterior monomial switches an entire constant, linear, or polar matrix.
    blocks = {}
    for term in phase:
        outer = sum(1 << outer_index[p] for p in bitlist(term & outside))
        inner = [inner_index[p] for p in bitlist(term & inside)]
        packed, linear, constant = blocks.get(outer, (0, 0, 0))
        if len(inner) == 2:
            a, b = inner
            packed ^= (1 << (a*d+b)) | (1 << (b*d+a))
        elif len(inner) == 1:
            linear ^= 1 << inner[0]
        elif not inner:
            constant ^= 1
        else:
            raise ValueError("coset restriction contains a cubic term")
        blocks[outer] = packed, linear, constant
    total = 0
    for assignment in range(1 << k):
        packed = linear = constant = 0
        for outer, (matrix, vector, sign) in blocks.items():
            if assignment & outer == outer:
                packed ^= matrix
                linear ^= vector
                constant ^= sign
        total += qgap(rows(packed, d), linear, constant)
    return total


def tests():
    from cancellation_geometry_v9 import gap
    from cancellation_geometry_v24 import monomials
    rng = Random(28013)
    count = 0
    for n in range(2, 10):
        variables = (1 << n) - 1
        for _ in range(8):
            F = frozenset(m for m in monomials(variables, 3) if rng.random() < .23)
            search = NullSpaceSearch(F, n)
            cover, _, _ = coordinate_cover(F, n)
            W, _ = search.discover(cover)
            assert coset_sum(F, n, W) == gap(F, variables)
            count += 1
    print(f"Exhaustive signed-gap comparisons passed: {count}", flush=True)


def bench(heldout=False):
    for seed, phase, mask, truth in circuit_cases(heldout):
        n = mask.bit_count()
        t = perf_counter()
        cover, proved, nodes = coordinate_cover(phase, n)
        coordinate_k = cover.bit_count()
        cover_time = perf_counter() - t
        t = perf_counter()
        search = NullSpaceSearch(phase, n)
        space, pooled_k = search.discover(cover)
        search_time = perf_counter() - t
        k = n - len(space)
        # Include verification and solver runtime for every pilot case.
        # Times cover the reduced phase, after the shared circuit preprocessing.
        def timed_sum(W):
            start = perf_counter()
            answer = coset_sum(phase, n, W)
            if answer != truth:
                raise AssertionError(f"Wrong signed sum for seed {seed}")
            return round(perf_counter() - start, 4)
        if max(k, coordinate_k) > 17:
            raise ValueError("This pilot benchmarks only codimensions up to 17")
        axes = list(bitlist(mask ^ cover))
        coord_s = timed_sum(axes)
        solve_s = timed_sum(space)
        start = perf_counter()
        crt, width, _ = exact_from_residues(phase, mask, max_width=17)
        if crt != truth:
            raise AssertionError(f"Wrong modular reference for seed {seed}")
        crt_s = perf_counter() - start
        # The kernel equations name parities in the input coordinates.
        checks = list(binary_kernel(space, mask))
        witness = [hex(a) for a in checks]
        print(dict(seed=seed,n=n,coordinate_k=coordinate_k,proved=proved,
                   pooled_k=pooled_k,selected_k=k,cosets=1<<k,exact_gap=truth,
                   cover_s=round(cover_time,4),search_s=round(search_time,4),
                   coordinate_solve_s=coord_s,solve_s=solve_s,
                   crt_width=width,crt_s=round(crt_s,4),parity_masks=witness),flush=True)


def profiles():
    """For each outer bit, compute the quadratic matrix update on the subspace."""
    from cancellation_geometry_v17 import complement
    for fresh in (False, True):
        for seed, phase, mask, _ in circuit_cases(fresh):
            n = mask.bit_count()
            cover, _, _ = coordinate_cover(phase, n)
            search = NullSpaceSearch(phase, n)
            W, _ = search.discover(cover)
            updates = []
            for a in complement(W, n):
                rr = search.slice(a)
                matrix = 0
                for i, b in enumerate(W):
                    covector = apply(rr,b)
                    row = sum(1 << j for j,c in enumerate(W)
                              if (covector & c).bit_count() % 2)
                    matrix |= row << (i*len(W))
                updates.append(matrix)
            ranks = sorted(matrix_rank(m, len(W)) for m in updates)
            # An extension-maximal W forces independence of these updates.
            assert len(echelon(updates)) == len(updates)
            # In binary reflected Gray order bit i flips 2^(k-i-1) times.
            # Assign the smallest updates to the most frequently flipped bits.
            k = len(ranks)
            rank_two_steps = sum(1 << (k-i-1) for i,r in enumerate(ranks) if r == 2)
            print(dict(seed=seed,inner_dimension=len(W), update_ranks=ranks,
                       distinct_matrices=1 << k, gray_steps=(1 << k)-1,
                       gray_rank_two_steps=rank_two_steps),flush=True)


if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'tests':
        tests()
    elif sys.argv[1] == 'profiles':
        profiles()
    elif sys.argv[1] in ('bench','holdout'):
        bench(heldout=sys.argv[1] == 'holdout')
    else:
        raise SystemExit("Choose tests, bench, holdout, or profiles.")
