"""Find fixed sign-reversing translations on whole blocks of parity cosets.

For the block's inner quadratic q_a(x), every common radical vector z gives
q_a(x+z)+q_a(x) = q_a(z)+q_a(0). This is a degree-at-most-two polynomial
in the varying outer bits a because the full phase is cubic. Its coefficients
are linear in z on the common radical. Solve for the constant polynomial 1.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

from bqp_experiment_v5 import binary_kernel
from cancellation_geometry_v17 import rows
from cancellation_geometry_v28 import NullSpaceSearch
from cancellation_geometry_v28_cases import circuit_cases
from cancellation_geometry_v28_cover import coordinate_cover
from cancellation_geometry_v29_shared import linear_combination, parity, phase_at
from cancellation_geometry_v29_stream import compile_stream


def linear_support(plan):
    """Absolute outer ANF of the inner linear coefficient, in stream bit order."""
    terms = {0: plan.initial_linear}
    for i, word in enumerate(plan.unconditional):
        bit = 1 << i
        terms[bit] = word >> 1
        for other, coefficient in plan.conditional[i]:
            terms[bit | other] = coefficient >> 1
    return {m: v for m, v in terms.items() if v}


def quadratic_anf(samples, h, pairs):
    """Return packed coefficients from values at zero, singletons and pairs."""
    const = samples[0]
    singles = [const ^ v for v in samples[1:h+1]]
    pair_coeffs = [const ^ singles[i] ^ singles[j] ^ v
                   for (i, j), v in zip(pairs, samples[h+1:])]
    return sum(value << i for i, value in enumerate([const] + singles + pair_coeffs))


def find_witness(radical, forms, h, pairs):
    """Eliminate the columns of z -> ANF, keeping their translation vectors."""
    pivots = {}
    for z in radical:
        values = [phase_at(rr, z) ^ parity(linear & z) for rr, linear in forms]
        column, vector = quadratic_anf(values, h, pairs), z
        while column:
            key = column.bit_length()
            if key not in pivots:
                pivots[key] = column, vector
                break
            col, vec = pivots[key]
            column ^= col
            vector ^= vec
    # Constant 1 is the least coefficient, so it lies in the span iff it is
    # itself a pivot of this highest-bit-first elimination.
    return pivots[1][1] if 1 in pivots else None


def certificates(plan, h):
    if not 0 <= h <= plan.k:
        raise ValueError("block width exceeds the outer dimension")
    fast = plan.matrix_deltas[:h]
    fast_rows = [row for delta in fast for row in rows(delta, plan.d) if row]
    pairs = list(combinations(range(h), 2))
    probes = [0] + [1 << i for i in range(h)] + [(1 << i) | (1 << j) for i, j in pairs]
    polar_offsets = [linear_combination(fast, a) for a in probes]
    support = linear_support(plan)
    witnesses = {}
    for high in range(1 << (plan.k-h)):
        offset = high << h
        anchor = plan.initial_matrix ^ linear_combination(plan.matrix_deltas, offset)
        radical = list(binary_kernel(fast_rows + rows(anchor, plan.d), (1 << plan.d)-1))
        if not radical:
            continue
        forms = []
        for probe, change in zip(probes, polar_offsets):
            a = offset | probe
            linear = 0
            for term, coeff in support.items():
                if (term & a) == term:
                    linear ^= coeff
            forms.append((rows(anchor ^ change, plan.d), linear))
        witness = find_witness(radical, forms, h, pairs)
        if witness is not None:
            witnesses[high] = witness
    return witnesses, len(probes)


def verify(plan, h, witnesses):
    """Independent post-discovery check against every streamed coset covered."""
    a = checks = 0
    matrix = plan.initial_matrix
    for flip, linear, _ in plan.walk():
        if flip is not None:
            a ^= 1 << flip
            matrix ^= plan.matrix_deltas[flip]
        z = witnesses.get(a >> h)
        if z is None:
            continue
        rr = rows(matrix, plan.d)
        if linear_combination(rr, z) or (phase_at(rr, z) ^ parity(linear & z)) != 1:
            raise AssertionError(f"Invalid sign flip at coset {a} with translation {z}")
        checks += 1
    assert checks == len(witnesses) * (1 << h)
    return checks


def sanity_check():
    # With inner bits x,y and outer bits a,b, take ab*x + (1+ab)*y.
    # Each basis translation fails somewhere. Flipping x and y works.
    phase = {1|4|8, 2, 2|4|8}
    plan = compile_stream(phase, 4, [1, 2])
    witnesses, probes = certificates(plan, 2)
    assert witnesses == {0: 3} and probes == 4
    assert verify(plan, 2, witnesses) == 4
    # Now the linear vectors are (1,0), (0,1), and (1,1). Every
    # restriction cancels, but these three constraints admit no fixed flip.
    rotating = compile_stream({1, 1|4, 1|4|8, 2|4}, 4, [1, 2])
    assert all(linear for _, linear, _ in rotating.walk())
    assert certificates(rotating, 2) == ({}, 4)


def diagnose(seeds, h):
    path = Path(__file__).with_name('cancellation_geometry_v29_verified.jsonl')
    refs = [json.loads(line) for line in path.read_text().splitlines()]
    wanted = set(seeds)
    for heldout in (False, True):
        if not any(r['seed'] in wanted and r['heldout'] == heldout for r in refs):
            continue
        for seed, phase, mask, _ in circuit_cases(heldout):
            if seed not in wanted:
                continue
            n = mask.bit_count()
            cover, _, _ = coordinate_cover(phase, n)
            space, _ = NullSpaceSearch(phase, n).discover(cover)
            plan = compile_stream(phase, n, space)
            width = min(plan.k, h)
            witnesses, probes = certificates(plan, width)
            checked = verify(plan, width, witnesses)
            ref = next((r for r in refs if r['seed'] == seed and r['method'] == f'shared{h}'
                        and r['per_coset_checked']), None)
            zero_count = None if not ref else ref['block_profile']['nonzero_cosets_per_block_histogram'].get('0', 0)
            assert zero_count is None or len(witnesses) <= zero_count
            example = next(iter(witnesses.items()), None)
            print(json.dumps(dict(seed=seed, block_bits=width, blocks=1 << (plan.k-width),
                                  max_probes_per_block=probes, certified=len(witnesses),
                                  actual_all_zero=zero_count, verified_sign_flips=checked,
                                  example_high_and_translation=example)), flush=True)
            wanted.remove(seed)
            if not wanted:
                return
    if wanted:
        raise ValueError(f"Seeds missing from reference suite: {sorted(wanted)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, default=[1613])
    parser.add_argument('--block-bits', type=int, default=8)
    args = parser.parse_args()
    sanity_check()
    diagnose(args.seeds, args.block_bits)
