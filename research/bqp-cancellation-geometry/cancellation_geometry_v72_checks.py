"""Paired four-second benchmark with exact independent validation."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from random import Random

from bqp_experiment_v5 import random_circuit, reference
import cancellation_geometry_v70_checks as bench
from cancellation_geometry_v71 import contract, decide as old
from cancellation_geometry_v71_checks import confirmation
from cancellation_geometry_v72 import decide, witnesses


def cases():
    for n in (10, 14, 18):
        for kind in ('direct', 'flag', 'perturbed reversal', 'spread reversal'):
            for j in range(4):
                key = f'cg72-blind-v1/{n}/{kind}/{j}'
                rng = Random(int.from_bytes(sha256(key.encode()).digest(), 'big'))
                initial = rng.randrange(1 << n)
                output = rng.randrange(n)
                count = (0, n//2, n, n//3)[j]
                prep = [('H', q) for q in rng.sample(range(n), count)]
                depth = (n, 2*n, 4*n, 12*n)[j] if kind == 'direct' else 12*n
                prefix = prep + random_circuit(n, depth, rng)
                gates = prefix.copy()
                if kind == 'flag':
                    output = n
                    gates.append(('CCX', *rng.sample(range(n), 2), output))
                if 'reversal' in kind:
                    a, b, c, d = rng.sample(range(n), 4)
                    gate = ('CCX', a, b, n)
                    gates += [gate, ('CCX', c, n, d), gate] + prefix[::-1]
                if kind == 'spread reversal':
                    # These leave the measured bit distribution invariant while
                    # redistributing probability among full basis strings.
                    spectators = [q for q in range(n) if q != output]
                    gates.extend(('H', q) for q in rng.sample(spectators, 2))
                if j % 2:
                    gates.append(('X', output))
                yield key, n, kind, gates, output, initial


def timed(solver, gates, output, initial):
    bench.decide = solver
    label, route, lo, hi, seconds = bench.timed(gates, output, initial)
    return dict(label=label, route=route, lower=lo, upper=hi, seconds=seconds)


def checked(result, p, actual):
    assert result['lower'] <= p <= result['upper'], result
    assert result['label'] not in ('ERROR',), result
    if actual != 'GAP':
        assert result['label'] in (actual, 'UNRESOLVED', 'TIMEOUT'), result


def run(development=False):
    panel = (x for x in confirmation() if x[1:3] == (18, 'perturbed reversal')) if development else cases()
    for j, (key, n, kind, gates, output, initial) in enumerate(panel):
        methods = [('baseline', old), ('candidate', decide)]
        answers = {}
        for name, solver in (methods if j % 2 == 0 else methods[::-1]):
            answers[name] = timed(solver, gates, output, initial)
        if kind == 'spread reversal':
            answers['witness_only'] = timed(witnesses, gates, output, initial)
        p = bench.truth(gates, output, initial)
        if n <= 10:
            assert p == reference(gates, output, initial)[0]
        actual = 'NO' if p <= Fraction(1, 3) else 'YES' if p >= Fraction(2, 3) else 'GAP'
        for result in answers.values():
            checked(result, p, actual)
        print(json.dumps(dict(key=key, data_wires=n, readout=kind, truth=p, actual=actual,
                              **answers), default=str), flush=True)


def selftest():
    # In both examples the output is certain and every basis outcome has mass 1/4.
    # The second circuit ends with H on the readout, disabling the terminal block.
    for gates, expected_route in [
        ([('H', 1), ('H', 2)], 'Hadamard block'),
        ([('H', 1), ('H', 2), ('H', 0), ('CX', 3, 0), ('H', 0)], 'pooled outcomes'),
    ]:
        ans = witnesses(gates)
        assert ans.label == 'NO'
        assert ans.method.startswith(expected_route)
    # An eliminated unary factor grows past int64 and is then sliced to a scalar.
    k = 70
    y = 1 << (2*k)
    x, z, w = y << 1, y << 2, y << 3
    f = {y | (3 << (2*j)) for j in range(k)} | {x | y, x | z, x | w}
    order = [1 << j for j in range(2*k)] + [y, x, z, w]
    assert contract(f, order, split_at=3) == 4 * (4**k + 2**k)
    # Compare the sliced and unsliced kernels on small random phases.
    rng = Random(720)
    for _ in range(120):
        n = rng.randrange(1, 9)
        f = set(rng.sample(range(1 << n), rng.randrange(1, min(24, 1 << n)+1)))
        seq = [1 << k for k in range(n)]
        rng.shuffle(seq)
        assert contract(f, seq) == contract(f, seq, split_at=2)
        g = random_circuit(max(n, 3), 25, rng)
        o = rng.randrange(max(n, 3))
        initial = rng.randrange(1 << max(n, 3))
        p = reference(g, o, initial)[0]
        ans = witnesses(g, o, initial)
        assert ans.lower <= p <= ans.upper


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        selftest()
    else:
        run(args.development)
