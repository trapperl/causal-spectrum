"""Post-benchmark probe. Certify a decision from one output basis amplitude."""
from fractions import Fraction
import json

from bqp_experiment_v5 import cancel_involutions, normalize, phase_polynomial
from cancellation_geometry_v37_planner import elimination_order
from cancellation_geometry_v50 import core
from cancellation_geometry_v69 import Certificate
from cancellation_geometry_v71 import contract, forecast


def decide(circuit, output=0, initial=0):
    # Try the input basis state after accounting for trailing classical gates.
    gates = cancel_involutions(normalize(circuit, output, initial))
    suffix = []
    while gates and gates[-1][0] != 'H':
        suffix.append(gates.pop())
    final = initial
    for _, *wires in reversed(suffix):
        if all((final >> q) & 1 for q in wires[:-1]):
            final ^= 1 << wires[-1]
    order = []
    phase, live, h = phase_polynomial(gates, initial, initial, retirement_order=order)
    reduced, active, scale = core(phase, live)
    choices = [(phase, live, order, 1)]
    if scale:
        greedy, _ = elimination_order(reduced, active, active.bit_count())
        choices.append((reduced, active, greedy, scale))
    eligible = []
    for poly, mask, seq, multiple in choices:
        entries, width = forecast(poly, mask, seq)
        if width <= 19 and entries <= 130_000_000:
            eligible.append((entries, poly, seq, multiple))
    if not eligible or not scale:
        return Certificate('no witness', Fraction(0), Fraction(1))
    _, poly, seq, multiple = min(eligible, key=lambda z: z[0])
    signed = multiple * contract(poly, seq)
    mass = Fraction(signed * signed, 1 << h)
    assert 0 <= mass <= 1
    if final & (1 << output):
        return Certificate('basis witness', mass, Fraction(1))
    return Certificate('basis witness', Fraction(0), 1 - mass)


if __name__ == '__main__':
    from pathlib import Path
    import cancellation_geometry_v70_checks as bench
    from cancellation_geometry_v71_checks import confirmation
    bench.decide = decide
    src = Path(__file__).with_name('cancellation_geometry_v71_confirmation.jsonl')
    rows = {r['key']: r for r in map(json.loads, src.read_text().splitlines())}
    for key, _, _, gates, output, initial in confirmation():
        row = rows[key]
        if row['actual'] == row['label']:
            continue
        label, method, lo, hi, seconds = bench.timed(gates, output, initial)
        valid = lo <= Fraction(row['truth']) <= hi
        assert valid and (label in ('UNRESOLVED', 'TIMEOUT') or label == row['actual'])
        print(json.dumps(dict(key=key, label=label, actual=row['actual'], route=method,
                              interval=[lo, hi], interval_valid=valid, seconds=seconds),
                         default=str), flush=True)
