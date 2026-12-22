"""Checks of the original-circuit path sums, affine slices, and sector bounds."""
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from random import Random

from bqp_experiment_v5 import reference
from cancellation_geometry_v6 import exact_from_residues
from paired_disagreement_families import (chain, clique, graph_probability, common_parity,
                                          dephasing_reduction, shared_control)
from paired_disagreements import (analyze, bias_upper, compile_paths, sector_mass, _paired,
                                  _split, _span, _sum_profiles)


def random_checks():
    rng = Random(51927)
    for i in range(180):
        sites = [3, 11, 16, 49]
        source = []
        for _ in range(rng.randrange(14)):
            name, k = rng.choice([('X', 1), ('CX', 2), ('CCX', 3), ('H', 1), ('H', 1)])
            source.append((name, *rng.sample(sites, k)))
        out = rng.choice(sites)
        truth = reference(source, out)[0]
        result = analyze(source, out, 256)
        assert result.certificate.lower <= truth <= result.certificate.upper
        paths = compile_paths(source, out)
        if not paths.impossible:
            origin, changes, kernel = _split(paths)
            if len(changes) <= 8:
                p = _sum_profiles(paths, origin, changes, kernel)
                assert (1-p if paths.complement else p) == truth
        if i < 48:
            g, z, cut, c = dephasing_reduction(source, out)
            assert reference(g, z)[0] == truth
            fresh = max(q for gate in g for q in gate[1:])+1
            dephased = g[:cut]+[('CX', c, fresh)]+g[cut:]
            assert reference(dephased, z)[0] == 3*truth/4
            wrapped = compile_paths(g, z)
            delta = wrapped.internal_by_wire[c][0]
            off = sector_mass(wrapped, [(delta, 1)], 1 << 12)
            assert off == truth/4 and sector_mass(wrapped, [(delta, 0)], 1 << 12) == 3*truth/4
            assert sector_mass(wrapped, [(delta, 1), (delta, 0)], 1) == 0
    assert analyze([], 10**8).certificate.upper == 0


def family_checks():
    for m in (1, 3, 8, 32, 64):
        for flip in (False, True):
            g, z = common_parity(m, flip)
            r = analyze(g, z, 4)
            assert (r.raw_differences, r.profile_rank, r.merged_dimensions) == (m+3, 2, m)
            assert r.certificate.lower == r.certificate.upper == Fraction(3 if flip else 1, 4)
            g, z = shared_control(m, flip)
            r = analyze(g, z, 4)
            p = (Fraction(1)+Fraction(1, 2**m))**2/4
            assert r.profile_rank == 2*m+1 and r.mixed_pins == 2
            assert r.certificate.lower == r.certificate.upper == (1-p if flip else p)
        for layers in (1, 2):
            g, z = chain(m, layers)
            r = analyze(g, z, 8)
            p = graph_probability(m, layers)
            assert r.certificate.lower <= p <= r.certificate.upper
            assert (r.profile_rank, r.mixed_pins, r.induced_triples) == (3*m*layers, 2*m*layers, 2*m*layers)
            assert r.normalization_exponent == 3*m*(layers-1)
            if m <= 3:
                assert reference(g, z)[0] == p
            if layers == 1 and m >= 8:
                assert r.certificate.upper < Fraction(1, 8)
            if layers == 2 and m >= 8:
                assert r.certificate.label == 'UNRESOLVED' and p <= Fraction(25, 32)**m
    for m in (2, 3, 12, 24):
        for flip in (False, True):
            g, z = clique(m, flip=flip)
            p = graph_probability(m, 2, complete=True)
            expected = 1-p if flip else p
            if m <= 3:
                assert reference(g, z)[0] == expected
            else:
                result = analyze(g, z)
                assert result.certificate.label == 'UNRESOLVED'
                assert p <= Fraction(25, 32)**m < Fraction(1, 3)
                assert result.profile_rank == 6*m and result.mixed_pins == 4*m
                print(f'{m}-site clique: {len(g)} gates, unresolved; true p = {expected}')
    for m in (2, 5, 12):
        g, z = chain(m)
        paths = compile_paths(g, z)
        poly, axes = _paired(paths)
        stitched = analyze(g, z, 16)
        assert stitched.table_width == 4 and stitched.certificate.lower == stitched.certificate.upper == graph_probability(m, 2)
        total, width, _ = exact_from_residues(poly, axes, max_width=10)
        assert Fraction(total, 1 << paths.hadamards) == graph_probability(m, 2)
        print(f'{m}-site two-layer chain: existing contraction width {width}, exact {graph_probability(m, 2)}')


def affine_checks():
    # Verify the single-triple cube-sign average and the outward dyadic rounding.
    def msign(x):
        return -1 if x & 7 == 7 else 1
    cube = 0
    for a, b, c in product(range(8), repeat=3):
        term = 1
        for mask in _span((a, b, c)):
            term *= msign(mask)
        cube += term
    assert Fraction(cube, 8**3) == Fraction(11, 32)
    for t in range(1, 100):
        q = bias_upper(t, 0)
        exact_power = Fraction(11, 32)**t
        assert q**8 >= exact_power and (q-Fraction(1, 4096))**8 < exact_power


def originals():
    for file, gf, of in [('switching_frames_witness.json', 'gates', 'output'),
                         ('combined_lift_witness.json', 'source_gates', 'source_output'),
                         ('combined_lift_witness.json', 'linked_gates', 'linked_output')]:
        saved = json.loads(Path(__file__).with_name(file).read_text())
        r = analyze(saved[gf], saved[of])
        print(f'{len(saved[gf])}-gate archived input: profile rank {r.profile_rank}, '
              f'mixed pins {r.mixed_pins}, {r.certificate.label}')


if __name__ == '__main__':
    random_checks()
    family_checks()
    affine_checks()
    originals()
    print('Paired path sums, signed halves, exact chains, and bias bounds verified.')
