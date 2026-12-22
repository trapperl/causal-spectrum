"""Exact checks for gate recognition, conditional uniformity, and the general reduction."""
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import reference
from late_readout_families import changed_comparison, comparison_pair
from shared_threshold import analyze
from shared_threshold_reduction import comparison_reduction
from shared_value_messages import decide


def flip_selected_words(m):
    # Reversible involution: complement every key bit iff original bits 0 and 1 differ.
    guard = m+1
    return [('CX', m, guard)] + [('CX', guard, i) for i in range(m, 2*m) if i != guard] + [
        ('CX', m, guard)]


def check_families():
    for m in (3, 5, 10, 12, 64, 128, 512):
        middle = flip_selected_words(m)
        for flip in (False, True):
            gates, out = comparison_pair(m, middle, flip)
            found = analyze(gates, out)
            assert [q for q, _ in found.shared] == list(range(m))
            assert all(a != b for a, b in zip(found.first_key, found.second_key))
            result = decide(gates, out, branch_budget=1)
            assert result == found.certificate
            assert (result.lower, result.upper) == ((Fraction(1, 2), 1) if flip else (0, Fraction(1, 2)))
            assert result.label == ('YES' if flip else 'NO')
            if m <= 5:
                assert reference(gates, out)[0] == (Fraction(3, 4) if flip else Fraction(1, 4))
        if m >= 5:
            g, out = changed_comparison(m)
            assert analyze(g, out).certificate.upper == Fraction(1, 8)
    # A fixed complement attains 1/2, outside the promise.
    g, out = comparison_pair(4, [('X', q) for q in range(4, 8)])
    assert analyze(g, out).certificate.upper == reference(g, out)[0] == Fraction(1, 2)
    g, out = comparison_pair(4, [])
    assert analyze(g, out).certificate.upper == reference(g, out)[0] == 0


def check_recognition():
    rng = Random(92356)
    m = 3
    for trial in range(48):
        # Some keys are changed by controls in the threshold word or an extra fair bit.
        # Every middle gate is reversible on the fair register.
        middle = []
        for _ in range(8):
            target = rng.randrange(m, 2*m)
            name, k = rng.choice([('X', 0), ('CX', 1), ('CCX', 2)])
            controls = rng.sample([q for q in [*range(2*m), 501] if q != target], k)
            middle.append((name, *controls, target))
        gates, out = comparison_pair(m, middle, bool(trial % 2))
        # Reorder local copy/XOR gates and controls in each seven-gate stage.
        starts = (8*m, 15*m+len(middle))
        for start in starts:
            for i in range(m):
                j = start + 7*i
                s = gates[j:j+7]
                gates[j:j+7] = [s[1], s[0], s[5], s[2], s[4], s[3], ('CCX', s[6][2], s[6][1], s[6][3])]
        gates.insert(0, ('H', 501))
        sites = sorted({q for gate in gates for q in gate[1:]})
        rng.shuffle(sites)
        rename = {q: 3+7*i for i, q in enumerate(sites)}
        gates = [(name, *(rename[q] for q in qs)) for name, *qs in gates]
        out = rename[out]
        cert = analyze(gates, out).certificate
        assert cert.lower <= reference(gates, out)[0] <= cert.upper
    g, out = comparison_pair(m, [('X', q) for q in range(m)])
    assert [q for q, _ in analyze(g, out).shared] == list(range(m, 2*m))
    g, out = comparison_pair(m, [('X', q) for q in range(2*m)])
    assert reference(g, out)[0] == Fraction(7, 8) and analyze(g, out) is None
    g, out = comparison_pair(m, [('CX', 2*m, m)])
    assert analyze(g, out) is None  # Comparator scratch feeds back into the fair register.
    g, out = comparison_pair(m, [])
    name, first, _, target = g[15*m-1]
    g[15*m-1] = (name, first, 0, target)
    assert analyze(g, out) is None  # Wrong most-significant truth table.
    g, out = comparison_pair(m, [])
    g[8*m+7:8*m+7] = [('CX', m, m+1), ('CX', m+1, m), ('CX', m, m+1)]
    assert analyze(g, out) is None  # The first comparison sampled incompatible versions.
    g, out = comparison_pair(m, [('H', m)])
    assert analyze(g, out) is None


def check_reduction():
    rng = Random(4411)
    cases = [([], 90), ([('X', 90)], 90),
             ([('H', 8), ('H', 4), ('CCX', 8, 4, 90)], 90)]
    for _ in range(40):
        gates = []
        for _ in range(10):
            name, k = rng.choice([('H', 1), ('X', 1), ('CX', 2), ('CCX', 3)])
            gates.append((name, *rng.sample((3, 7, 14), k)))
        cases.append((gates, rng.choice((3, 7, 14))))
    for source, out in cases:
        p = reference(source, out)[0]
        gates, measured = comparison_reduction(source, out)
        expected = Fraction(1, 8) + Fraction(3, 4)*(3*p**2-2*p**3)
        assert reference(gates, measured)[0] == expected
        assert analyze(gates, measured) is None
        if p <= Fraction(1, 3):
            assert expected <= Fraction(23, 72)
        elif p >= Fraction(2, 3):
            assert expected >= Fraction(49, 72)


if __name__ == '__main__':
    check_families()
    check_recognition()
    check_reduction()
    print('Both decisions through 512-bit words; permutation can change all bits simultaneously.')
    print('48 relabelled, rescheduled circuits matched statevectors; malformed comparators and snapshots rejected.')
    print('All 43 source circuits gave the predicted transformed probability by exact statevector simulation.')
