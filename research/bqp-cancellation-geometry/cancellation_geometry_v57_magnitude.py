"""After-the-fact test of the sharpest symmetric bound on a single omitted cell.

Run after R57. Exact values are used only to diagnose the existing certificate.
Each cell is tested separately with the other three fully known.
"""
from fractions import Fraction
import json

from cancellation_geometry_v57 import circuit, interval, reduce_circuit, route, verdict


def analyze(row):
    _, residual = reduce_circuit(circuit(row['data_wires'], row['seed']))
    exact, values, bounds = route(residual, False, audit=True)
    truth = Fraction(row['p'])
    assert tuple(exact['interval']) == (truth,truth)
    total = sum(value for value, _ in values.values())
    den = residual[2]
    records = []
    for i, (value, entries) in values.items():
        if entries == 0:
            continue
        others = total - value
        current = interval(others, bounds[i], den)
        tight = interval(others, abs(value), den)
        flipped = (1-Fraction(others-value,den))/2
        opposite = 'NO' if row['side']=='YES' else 'YES'
        assert current[0] <= tight[0] <= truth <= tight[1] <= current[1]
        records.append(dict(cell=i,entries=entries,degree_interval=current,
                            exact_magnitude_interval=tight,
                            can_skip_now=verdict(*current)==row['side'],
                            can_skip_with_exact_magnitude=verdict(*tight)==row['side'],
                            reversed_sign_probability=flipped,
                            opposite_promised_label=(0<=flipped<=1 and
                                                     verdict(flipped,flipped)==opposite)))
    return dict(seed=row['seed'],panel=row['panel'],cells=records)


if __name__=='__main__':
    with open('cancellation_geometry_v57_results.jsonl') as stream:
        for row in map(json.loads,stream):
            if row.get('stage')=='four cells' and 'oracle' in row:
                print(json.dumps(analyze(row),default=str),flush=True)
