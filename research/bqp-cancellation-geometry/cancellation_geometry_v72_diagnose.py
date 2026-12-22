"""Measure where the frozen witness search spent its time on fresh misses."""
from fractions import Fraction
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import cancellation_geometry_v72 as solver
from cancellation_geometry_v72_checks import cases


def run():
    path = Path(__file__).with_name('cancellation_geometry_v72_confirmation.jsonl')
    rows = {r['key']: r for r in map(json.loads, path.read_text().splitlines())
            if r['actual'] != 'GAP' and r['candidate']['label'] != r['actual']}
    original = solver.amplitude_mass
    for key, _, _, gates, output, initial in cases():
        if key not in rows:
            continue
        calls = []
        def record(prefix, start, end):
            before = monotonic()
            answer = original(prefix, start, end)
            calls.append(dict(gates=len(prefix), endpoint=end, mass=answer,
                              seconds=round(monotonic()-before, 4)))
            return answer
        start = monotonic()
        with patch.object(solver, 'amplitude_mass', record):
            cert = solver.witnesses(gates, output, initial)
        elapsed = monotonic() - start
        p = Fraction(rows[key]['truth'])
        assert cert.lower <= p <= cert.upper
        assert cert.label in ('UNRESOLVED', rows[key]['actual'])
        print(json.dumps(dict(key=key, calls=calls, label=cert.label, route=cert.method,
                              lower=cert.lower, upper=cert.upper, seconds=round(elapsed, 4)),
                         default=str), flush=True)


def oracle_pairs():
    """Exact reference only. Reveal whether a sufficient pair exists at all."""
    from heapq import nlargest
    from cancellation_geometry_v70_checks import integer_state

    path = Path(__file__).with_name('cancellation_geometry_v72_confirmation.jsonl')
    rows = {r['key']: r for r in map(json.loads, path.read_text().splitlines())
            if r['actual'] != 'GAP' and r['candidate']['label'] != r['actual']}
    for key, _, _, gates, output, initial in cases():
        if key not in rows:
            continue
        row = rows[key]
        state, h = integer_state(gates, output, initial)
        wanted = int(row['actual'] == 'YES')
        top = nlargest(2, ((abs(int(a)), i) for i, a in enumerate(state.flat)
                           if ((i >> output) & 1) == wanted))
        masses = [Fraction(a*a, 1 << h) for a, i in top]
        indices = [i for a, i in top]
        distance = (indices[0] ^ indices[1]).bit_count()
        p = Fraction(row['truth'])
        assert sum(masses) <= (p if wanted else 1-p)
        print(json.dumps(dict(key=key, output=output, endpoints=indices, masses=masses,
                              total=sum(masses), distance=distance), default=str), flush=True)


def raw_block(circuit, output=0, initial=0):
    """Preserve the original terminal Hadamard layer as a possible basis choice."""
    gates = solver.normalize(circuit, output, initial)
    suffix = []
    while gates and gates[-1][0] != 'H':
        suffix.append(gates.pop())
    return (solver.terminal_block(gates, suffix[::-1], output, initial)
            or solver.Certificate('no raw terminal block', Fraction(0), Fraction(1)))


def retry_raw_block():
    from cancellation_geometry_v72_checks import checked, timed
    path = Path(__file__).with_name('cancellation_geometry_v72_confirmation.jsonl')
    rows = {r['key']: r for r in map(json.loads, path.read_text().splitlines())
            if r['actual'] != 'GAP' and r['candidate']['label'] != r['actual']}
    for key, _, _, gates, output, initial in cases():
        if key in rows:
            result = timed(raw_block, gates, output, initial)
            checked(result, Fraction(rows[key]['truth']), rows[key]['actual'])
            print(json.dumps(dict(key=key, **result), default=str), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--oracle-pairs', action='store_true')
    parser.add_argument('--raw-block', action='store_true')
    args = parser.parse_args()
    if args.raw_block:
        retry_raw_block()
    elif args.oracle_pairs:
        oracle_pairs()
    else:
        run()
