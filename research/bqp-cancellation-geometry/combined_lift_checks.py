"""Replay the default combined solver on the two probability-preserving encodings."""
import json
from fractions import Fraction
from pathlib import Path

from bqp_experiment_v5 import cone, reference
from coverage_reduction import lift, prepare_cell
from pauli_block_join import compile_frame, components, decide, multiply, solve
from pauli_block_join_checks import cat_bank
from reachable_readout import Analysis


def assert_miss(gates, output):
    result = decide(gates, output)
    assert (result.label, result.lower, result.upper) == ('UNRESOLVED', 0, 1), result
    return result


def cell_identities():
    # Enumerate the populated rows of each cell. All H gates precede a permutation.
    for last in (False, True):
        support = {0}
        for name, *wires in prepare_cell(0, last=last):
            bit = 1 << wires[-1]
            if name == 'H':
                assert all(not (row & bit) for row in support)
                support |= {row ^ bit for row in support}
            else:
                mask = sum(1 << w for w in wires[:-1])
                support = {row ^ bit if row & mask == mask else row for row in support}
        assert len(support) == 8
        for row in support:
            a, b, c, d = ((row >> j) & 1 for j in range(4))
            assert (a & b) == ((c ^ ((a & b) if last else 0)) & d)


def six_wire_case():
    data = json.loads(Path(__file__).with_name('combined_lift_witness.json').read_text())
    gates = [tuple(g) for g in data['source_gates']]
    output = data['source_output']
    assert data['initial'] == output == 0 and len(gates) == 94
    assert reference(gates, output)[0] == Fraction(21, 64) < Fraction(1, 3)
    assert_miss(gates, output)
    print('6-wire source, 94 gates, p = 21/64, default solver UNRESOLVED', flush=True)
    for linked in (False, True):
        transformed, out = lift(gates, output, phase_links=linked)
        assert out == 30 and len(transformed) == (163 if linked else 145)
        if linked:
            assert data['linked_output'] == out
            assert transformed == [tuple(g) for g in data['linked_gates']]
        assert_miss(transformed, out)
        staged = Analysis(transformed, out).decide(fallback=solve)
        assert (staged.label, staged.lower, staged.upper) == ('UNRESOLVED', 0, 1)
        print(len(transformed), 'gates, linked =', linked, 'default and staged both unresolved', flush=True)


def correlated_pair():
    for flipped in (False, True):
        source = cat_bank(8, flipped)
        truth = Fraction(3 if flipped else 1, 4)
        assert reference(source)[0] == truth
        bare = decide(source)
        assert bare.lower == bare.upper == truth
        plain, out = lift(source)
        control = decide(plain, out)
        assert control.lower == control.upper == truth
        linked, out = lift(source, phase_links=True)
        assert out == 48 and len(linked) == 132 + flipped
        assert_miss(linked, out)

        triples, measured, _ = compile_frame(linked, out)
        blocks = components(triples)
        assert len(blocks) == 1 and len(blocks[0]) == 41
        terms, sizes = {(0, 0): 1}, []
        for axes in list(reversed(blocks[0]))[:5]:
            terms = multiply(terms, axes, left=True, measured=measured)
            terms = multiply(terms, axes, left=False, measured=measured)
            sizes.append(len(terms))
        assert sizes == [4, 10, 40, 160, 640]
        assert solve(linked, out).method == 'local block Pauli term cap'

        analysis = Analysis(linked, out)
        cut = 100 + int(flipped)
        assert (cut, 0, 0) in analysis.transitions(len(linked), analysis.out)
        assert cone(linked[:cut], 0) == source
        staged = analysis.decide(fallback=solve)
        assert staged.lower == staged.upper == truth
        print(len(linked), 'gates, p =', truth, 'default unresolved, staged exact', flush=True)


if __name__ == '__main__':
    cell_identities()
    six_wire_case()
    correlated_pair()
