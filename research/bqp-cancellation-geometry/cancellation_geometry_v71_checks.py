"""Locked confirmation panel and optional replay of the original panel."""
import argparse
from hashlib import sha256
from random import Random

import cancellation_geometry_v70_checks as bench
from bqp_experiment_v5 import random_circuit
from cancellation_geometry_v71 import decide


def confirmation():
    for n in (6, 10, 14, 18):
        for kind in ('direct', 'flag', 'perturbed reversal'):
            for j in range(6):
                key = f'cg71-confirm-v1/{n}/{kind}/{j}'
                rng = Random(int.from_bytes(sha256(key.encode()).digest(), 'big'))
                initial = rng.randrange(1 << n)
                output = rng.randrange(n)
                prep = [('H', q) for q in rng.sample(range(n), (0, n//2, n)[j%3])]
                prefix = prep + random_circuit(n, 12*n, rng)
                gates = prefix.copy()
                if kind == 'flag':
                    output = n
                    gates.append(('CCX', *rng.sample(range(n), 2), output))
                elif kind == 'perturbed reversal':
                    # Flip d iff three data bits are 1, and uncompute the clean wire.
                    a, b, c, d = rng.sample(range(n), 4)
                    gates += [('CCX', a, b, n), ('CCX', c, n, d), ('CCX', a, b, n)]
                    gates += prefix[::-1]
                if j % 2:
                    gates.append(('X', output))
                yield key, n, kind, gates, output, initial


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    bench.decide = decide
    if not args.replay:
        bench.cases = confirmation
    bench.run()
