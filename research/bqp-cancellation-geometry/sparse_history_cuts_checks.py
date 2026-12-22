"""Check the cut search, coherent handoffs and the all-cuts obstruction."""
from fractions import Fraction
import json
from pathlib import Path
from random import Random

from bqp_experiment_v5 import reference, BudgetExceeded
from input_diagonal_groups import analyze, compile_observable
from input_diagonal_groups_checks import banks
from outcome_overlap import evolve
from shared_value_messages import decide
from sparse_history_cuts import certificate, overlap


def ordered_banks(m, flip=False):
    gates, output = banks(m, private=True, links=True, guard=True, flip=flip)
    first_private, end = 1 + 2*m, 1 + 3*m
    return gates[first_private:end] + gates[:first_private] + gates[end:], output


def coherent_checks():
    rng = Random(91739)
    for _ in range(120):
        state = {s: rng.choice((-3, -1, 1, 2)) for s in rng.sample(range(16), 5)}
        gates = []
        for _ in range(12):
            name, k = rng.choice((('H', 1), ('X', 1), ('CX', 2), ('CCX', 3)))
            gates.append((name, *rng.sample(range(4), k)))
        out = rng.randrange(4)
        final = state
        for name, *qs in gates:
            final = evolve(final, (name, 1 << qs[-1], sum(1 << q for q in qs[:-1])))
        truth = Fraction(sum(a*a for x, a in final.items() if x & (1 << out)),
                         sum(a*a for a in final.values()))
        assert overlap(compile_observable(gates, out), state, 1024) == truth
    assert overlap(compile_observable([('H', 0)], 0), {0: 1, 1: 1}, 1) == 0
    assert overlap(compile_observable([('H', 0)], 0), {0: 1, 1: -1}, 1) == 1
    for gates, output, expected in (([], 8, 0), ([('X', 10**6)], 10**6, 1)):
        assert certificate(gates, output, 1).lower == expected


def meeting_check():
    gates = [
        ('H',3), ('H',0), ('H',2), ('CCX',2,3,1), ('CCX',1,2,3), ('CCX',4,2,1),
        ('CCX',2,1,0), ('CCX',3,2,0), ('H',4), ('H',0), ('H',2), ('CX',0,4),
        ('CCX',4,2,1), ('CX',0,1), ('CX',1,0), ('CX',2,0), ('H',2), ('H',3),
        ('H',1), ('CX',3,2), ('CCX',1,3,2), ('CX',1,2), ('CX',2,3), ('CCX',0,4,2),
        ('H',4), ('H',2), ('H',3), ('CX',2,4), ('CCX',4,3,2), ('CCX',1,3,2),
        ('CCX',3,1,2), ('CX',2,1)]
    assert analyze(gates, 0, 8).probability is None
    result = certificate(gates, 0, 8)
    assert result.cut == 8 and result.lower == result.upper == reference(gates, 0)[0] == Fraction(1,4)
    try:
        reference(gates, 0, max_states=8)
    except BudgetExceeded:
        pass
    else:
        raise AssertionError('expected the full forward state to exceed the cap')


def family_checks():
    for m in (2, 3, 5, 10, 12):
        for flip in (False, True):
            gates, out = ordered_banks(m, flip)
            truth = (1-Fraction(3,4)**m)/4
            if flip:
                truth = 1-truth
            if m <= 3:
                assert reference(gates, out)[0] == truth
            if m >= 5:
                assert certificate(gates, out, 8) is None
            label = decide(gates, out)
            assert label.label == ('YES' if flip else 'NO')
            assert label.lower <= truth <= label.upper
    # Check each reachable conditional diagonal entry at a small strict cap.
    gates, out = ordered_banks(5)
    for cut in range(4):
        obs = compile_observable(gates[cut:], out)
        for bits in range(1 << cut):
            assert overlap(obs, {bits << 11: 1}, 8) is None


def archived_checks():
    data = json.loads(Path(__file__).with_name('combined_lift_witness.json').read_text())
    for flip in (False, True):
        for key in ('source', 'linked'):
            out = data[key + '_output']
            gates = data[key + '_gates'] + ([('X', out)] if flip else [])
            cert = decide(gates, out)
            if key == 'source':
                assert cert.lower == cert.upper == Fraction(43 if flip else 21, 64)
            else:
                assert cert.label == 'UNRESOLVED'


if __name__ == '__main__':
    coherent_checks()
    meeting_check()
    family_checks()
    archived_checks()
    print('Coherent handoffs, a strict mixed-cut gain, both bank polarities and the archived public decisions passed.')
