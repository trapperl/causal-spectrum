"""Circuit benchmarks with reference signed gaps, reusing the Round 27 recipes."""
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import bitlist, random_circuit, reference
from cancellation_geometry_v13 import ordered_tree
from cancellation_geometry_v15 import search
from cancellation_geometry_v16 import checkpoint
from cancellation_geometry_v17 import compact
from cancellation_geometry_v21 import reduce_sector

# Each held-out circuit has the same gate recipe, input size and depth as its partner.
# Seed offset is fixed across all five, independent of any solver output.
RECIPES = (
    (8, 75, 912, False),
    (12, 140, 914, False),
    (10, 110, 1612, True),
    (12, 140, 1613, True),
    (10, 110, 1402, False),
)
HELDOUT_OFFSET = 280000


def circuit_cases(heldout=False, *, offset=HELDOUT_OFFSET):
    """Yield (seed, compact cubic phase, variable mask, exact signed gap).

    Like the Round 27 benchmark, skip cases that preprocessing resolves
    before producing a nonempty residual. The reference simulator is used
    only for checking the residual's signed gap.
    """
    for n, depth, original_seed, extended in RECIPES:
        seed = original_seed + (offset if heldout else 0)
        gates = [('H', q) for q in range(n)] + random_circuit(n, depth, Random(seed))
        if extended:
            gates.extend([('H', n), ('H', n + 1), ('CCX', n, n + 1, n + 2),
                          ('CCX', 0, n + 2, n + 3)])
            output = n + 3
        else:
            gates.append(('CCX', 3, n - 2, n))
            output = n
        probability, _ = reference(gates, output)
        phase, mask, normalization = checkpoint(gates, output)
        order = list(bitlist(mask))
        root, _ = ordered_tree(phase, order)
        phase, mask, exponent, *_ = search(phase, mask, order, steps=2, initial=root)
        residual, active, factor, _ = reduce_sector(phase, mask)
        if not factor or not active:
            continue
        truth = (1 - 2 * probability) * normalization / (Fraction(2)**exponent * factor)
        assert truth.denominator == 1
        yield seed, compact(residual, active), (1 << active.bit_count()) - 1, int(truth)


if __name__ == '__main__':
    from cancellation_geometry_v6 import exact_from_residues, factor_width
    for heldout in (False, True):
        for seed, phase, mask, truth in circuit_cases(heldout):
            width = factor_width(phase, mask)
            checked = width <= 17
            if checked:
                result, _, _ = exact_from_residues(phase, mask, max_width=17)
                assert result == truth
            print(seed, mask.bit_count(), width, truth, 'CRT verified' if checked
                  else 'statevector reference', flush=True)
