"""Regression tests for sources recovered from the fixed comparison reduction."""
import json
from fractions import Fraction
from pathlib import Path
from random import Random

from bqp_experiment_v5 import reference
from cancellation_geometry_v69 import Certificate
from coverage_reduction import lift
from reduced_key import KeyResult, decode, majority
from shared_threshold_reduction import comparison_reduction
from shared_value_messages import decide, decide_key


def small_checks():
    rng = Random(1755)
    cases = [([], 601), ([('X', 601)], 601), ([('H', 601)], 601), ([('H', 17)], 80)]
    for _ in range(40):
        gates = []
        for _ in range(8):
            name, arity = rng.choice([('H', 1), ('X', 1), ('CX', 2), ('CCX', 3)])
            gates.append((name, *rng.sample([0, 4, 9], arity)))
        cases.append((gates, rng.choice([0, 4, 9])))
    for source, flag in cases:
        p = reference(source, flag)[0]
        g, o = comparison_reduction(source, flag)
        answer = decide_key(g, o)
        # Directly measure a low key bit just before the comparator. It is 1 iff key=3.
        end = 3 + 3*len(source) + 3 + 4
        q = 1-reference(g[:end], g[end-1][-1])[0]
        assert q == majority(p) and answer.zero == (q, q) and answer.three == (1-q, 1-q)
        assert answer.likelier == (None if p == Fraction(1, 2) else (0 if p > Fraction(1, 2) else 3))
        result = decide(g, o)
        assert result.lower == result.upper == reference(g, o)[0]
        sites = sorted({w for gate in g for w in gate[1:]})
        rng.shuffle(sites)
        names = {q: 10**6+31*i for i, q in enumerate(sites)}
        renamed = [(name, *(names[w] for w in qs)) for name, *qs in g]
        assert decide_key(renamed, names[o]).zero == (q, q)
    g, o = comparison_reduction([('X', 10)], 10)
    for i in (0, 4, 9, len(g)-1):
        edited = g.copy()
        edited[i] = ('X' if g[i][0] == 'H' else 'H', g[i][-1])
        assert decode(edited, o) is None
    assert decode(g, 900) is None and decode(g[:-1], o) is None
    # Share the second copy's target with the first at a single gate.
    fused = g.copy()
    fused[4] = fused[3]
    assert decode(fused, o) is None


def bounds_checks():
    unknown = Certificate('unknown', Fraction(0), Fraction(1))
    result = KeyResult(unknown, Certificate('wrapper bound', Fraction(1, 8), Fraction(5, 16)))
    assert result.zero == (0, Fraction(1, 4)) and result.likelier == 3
    for p in (Fraction(1, 3), Fraction(2, 3)):
        result = KeyResult(Certificate('boundary', p, p))
        assert result.likelier == (3 if p < Fraction(1, 2) else 0)
    # Conditional decision may be sharper than the unconditional interval.
    result = KeyResult(Certificate('one-sided', Fraction(0), Fraction(3, 5)))
    assert result.zero[1] > Fraction(1, 2) and result.likelier == 3
    assert result.comparison().upper == Fraction(1, 8) + Fraction(3, 4)*majority(Fraction(3, 5))


def archived_checks():
    root = Path(__file__).parent
    small = json.loads((root/'switching_frames_witness.json').read_text())
    for flip in (False, True):
        flag = small['output']
        g = small['gates'] + ([('X', flag)] if flip else [])
        wrapped, o = comparison_reduction(g, flag)
        result = decide_key(wrapped, o)
        p = Fraction(17 if flip else 47, 64)
        assert reference(g, flag)[0] == p
        assert result.zero == (majority(p), majority(p))
        assert result.likelier == (3 if flip else 0)

    archived = json.loads((root/'combined_lift_witness.json').read_text())
    original = [tuple(g) for g in archived['source_gates']]
    p = reference(original, archived['source_output'])[0]
    assert p == Fraction(21, 64)
    gates, flag = lift(original, archived['source_output'], phase_links=True)
    assert (gates, flag) == ([tuple(g) for g in archived['linked_gates']], archived['linked_output'])
    for flip in (False, True):
        wrapped, o = comparison_reduction(gates + ([('X', flag)] if flip else []), flag)
        result = decide_key(wrapped, o)
        assert result.likelier is None and result.zero == (0, 1)
        assert result.source.label == result.wrapped.label == 'UNRESOLVED'
        assert result.comparison().label == 'UNRESOLVED'
        truth = majority(1-p if flip else p)
        assert truth == Fraction(97997 if flip else 33075, 131072)
        print(f'{len(wrapped)} gates: undecided; true P(key = 0) = {truth}', flush=True)


if __name__ == '__main__':
    small_checks()
    bounds_checks()
    archived_checks()
    print('44 directly simulated keys, relabellings, malformed gates, both promise boundaries, and archived cases passed.')
