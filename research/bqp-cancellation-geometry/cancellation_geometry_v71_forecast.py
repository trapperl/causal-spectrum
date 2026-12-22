"""Estimate the three exact contraction plans past the checked benchmark widths."""
from hashlib import sha256
import json
from random import Random

from bqp_experiment_v5 import decision_polynomial, random_circuit
from cancellation_geometry_v37_planner import elimination_order
from cancellation_geometry_v50 import core
from cancellation_geometry_v71 import forecast


def plans(gates, output, initial):
    order = []
    phase, live, _ = decision_polynomial(gates, output, initial, retirement_order=order)
    reduced, active, scale = core(phase, live)
    greedy, _ = elimination_order(reduced, active, active.bit_count())
    forecasts = {
        'raw temporal': forecast(phase, live, order),
        'reduced temporal': forecast(reduced, active, [x for x in order if x & active]),
        'reduced min-fill': forecast(reduced, active, greedy),
    }
    eligible = scale == 0 or any(w <= 19 and e <= 130_000_000 for e, w in forecasts.values())
    return forecasts, scale == 0, eligible


def run():
    for n in (18, 22, 26, 30):
        for j in range(8):
            key = f'cg71-cost-v1/{n}/{j}'
            rng = Random(int.from_bytes(sha256(key.encode()).digest(), 'big'))
            initial = rng.randrange(1 << n)
            gates = [('H', q) for q in rng.sample(range(n), (0, n//2, n)[j%3])]
            gates += random_circuit(n, 12*n, rng)
            output = rng.randrange(n)
            if j % 2:
                output = n
                gates.append(('CCX', *rng.sample(range(n), 2), n))
            forecasts, zero, eligible = plans(gates, output, initial)
            print(json.dumps(dict(key=key, data_wires=n, forecasts=forecasts,
                                  zero=zero, eligible=eligible)), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--diagnose', action='store_true')
    if parser.parse_args().diagnose:
        from cancellation_geometry_v71_checks import confirmation
        from pathlib import Path
        results = Path(__file__).with_name('cancellation_geometry_v71_confirmation.jsonl')
        misses = {row['key'] for row in map(json.loads, results.read_text().splitlines())
                  if row['label'] != row['actual']}
        for key, n, _, gates, output, initial in confirmation():
            if key in misses:
                forecasts, zero, eligible = plans(gates, output, initial)
                print(json.dumps(dict(key=key, forecasts=forecasts, zero=zero, eligible=eligible)))
    else:
        run()
