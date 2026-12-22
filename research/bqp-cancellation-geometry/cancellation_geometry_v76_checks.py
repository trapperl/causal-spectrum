"""Replay older misses or compare the frozen Round 74 and 75 solvers on guarded circuits."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
from random import Random

from bqp_experiment_v5 import random_circuit
from cancellation_geometry_v70_checks import truth
from cancellation_geometry_v72_checks import cases as cases72, checked, timed
from cancellation_geometry_v73_checks import cases as cases73
from cancellation_geometry_v75_checks import baseline, decide, diagnostic, single
from cancellation_geometry_v75_diagnose import explain


def guarded(n, seed, flip):
    rng = Random(seed)
    guards = [('H', q) for q in (2, 3, 4, 5)]
    guards += [('CCX', 2, 3, 0), ('X', 1), ('CCX', 4, 5, 1)]
    core = [('H', q) for q in range(n)] + random_circuit(n, 12*n, rng)
    core += [('CX', *rng.sample(range(n), 2)) for _ in range(7*n)]
    gates = guards + [(name, *(q+6 for q in wires)) for name, *wires in core]
    gates.append(('CCX', 0, 6, 1))
    if flip:
        gates.append(('X', 1))
    return gates, core


def compare(gates, output, initial, reverse):
    methods = [('baseline', baseline), ('integrated', decide)]
    results = {k: timed(fn, gates, output, initial)
               for k, fn in (methods[::-1] if reverse else methods)}
    results['one'] = timed(single, gates, output, initial)
    results['parity'] = timed(diagnostic, gates, output, initial)
    if results['parity']['label'] not in ('TIMEOUT', 'ERROR'):
        results['parity']['route'] = json.loads(results['parity']['route'])
    return results


def emit(p, results, **fields):
    actual = 'YES' if p >= Fraction(2, 3) else 'NO' if p <= Fraction(1, 3) else 'GAP'
    for result in results.values():
        checked(result, p, actual)
    print(json.dumps(dict(**fields, exact=p, actual=actual, **results), default=str), flush=True)


def challenges():
    panel = [(12, 76001, False), (16, 76001, False), (18, 76001, False),
             (16, 76002, False), (16, 76003, True)]
    for i, (n, seed, flip) in enumerate(panel):
        gates, core = guarded(n, seed, flip)
        results = compare(gates, 1, 0, i % 2)
        r = truth(core, 0, 0)
        p = Fraction(3, 4) - r/8
        if flip:
            p = 1-p
        direct = n <= 16
        if direct:
            assert truth(gates, 1, 0) == p
        emit(p, results, seed=seed, core_wires=n, wires=n+6, gates=len(gates),
             flip=flip, core_probability=r, full_vector_checked=direct)


def replay():
    for version, field, cases in [(72, 'candidate', cases72), (73, 'new', cases73)]:
        path = Path(__file__).with_name(f'cancellation_geometry_v{version}_confirmation.jsonl')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        misses = {(r['key'], r.get('form', 'original')): r for r in rows
                  if r['actual'] in ('YES', 'NO') and r[field]['label'] != r['actual']}
        for key, n, kind, *rest in cases():
            form, gates, output, initial = rest if version == 73 else ['original', *rest]
            if (key, form) in misses:
                results = compare(gates, output, initial, False)
                p = truth(gates, output, initial)
                assert p == Fraction(misses[key, form]['truth'])
                emit(p, results, key=key, form=form, search=explain(gates, output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    if parser.parse_args().replay:
        replay()
    else:
        challenges()
