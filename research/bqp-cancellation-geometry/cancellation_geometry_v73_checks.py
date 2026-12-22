"""Paired validation of interior decision certificates under equivalent encodings."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from random import Random

from bqp_experiment_v5 import random_circuit, reference
from cancellation_geometry_v69 import Certificate
from cancellation_geometry_v70_checks import truth
from cancellation_geometry_v72 import decide as baseline
from cancellation_geometry_v72_checks import timed, checked
from cancellation_geometry_v73 import decide, outgoing, prefix_matches, projected_mass, transport


def reorder(gates, rng):
    gates = gates.copy()
    for _ in range(8 * len(gates)):
        i = rng.randrange(len(gates)-1)
        if set(gates[i][1:]).isdisjoint(gates[i+1][1:]):
            gates[i], gates[i+1] = gates[i+1], gates[i]
    return gates


def cases(namespace="cg73-blind-v1", widths=(10, 18)):
    for n in widths:
        for kind in ('direct', 'sparse H direct', 'plain reversal', 'buried preserving', 'buried mixing'):
            for j in range(4):
                key = f'{namespace}/{n}/{kind}/{j}'
                rng = Random(int.from_bytes(sha256(key.encode()).digest(), 'big'))
                initial = rng.randrange(1 << n)
                output = rng.randrange(n)
                count = (0, n//2, n, n//3)[j]
                prep = [('H', q) for q in rng.sample(range(n), count)]
                if kind == 'direct':
                    gates = prep + random_circuit(n, (1, 3, 8, 12)[j]*n, rng)
                elif kind == 'sparse H direct':
                    gates = []
                    for t in range(12*n):
                        name, arity = rng.choice([('X',1), ('CX',2), ('CCX',3)])
                        if rng.random() < 0.09:
                            name, arity = 'H', 1
                        gates.append((name, *rng.sample(range(n), arity)))
                else:
                    prefix = prep + random_circuit(n, 12*n, rng)
                    a, b, c, d = rng.sample(range(n), 4)
                    middle = [('CCX', a, b, n), ('CCX', c, n, d), ('CCX', a, b, n)]
                    gates = prefix + middle + prefix[::-1]
                if kind.startswith('buried'):
                    a, b, c, d, t = rng.sample([q for q in range(n) if q != output], 5)
                    target = output if kind == 'buried mixing' else t
                    gates += [('H', a), ('H', b), ('H', c), ('CCX', a, b, n),
                              ('CCX', c, n, target), ('CCX', a, b, n),
                              ('H', a), ('CX', a, b), ('H', b), ('CCX', output, b, c),
                              ('H', c), ('CX', a, c),
                              ('CX', output, d), ('CX', d, output), ('CX', output, d)]
                    output = d
                if j % 2:
                    gates.append(('X', output))
                yield key, n, kind, 'original', gates, output, initial
                if kind.startswith('buried'):
                    yield key, n, kind, 'reordered', reorder(gates,rng), output, initial


def diagnostic(gates, output, initial):
    evidence = []
    cert = transport(gates, output, initial, evidence=evidence)
    return Certificate(json.dumps(dict(route=cert.method, attempts=evidence), default=str),
                       cert.lower, cert.upper)


def run():
    originals = {}
    for k, (key, n, kind, form, gates, output, initial) in enumerate(cases()):
        methods = [('old', baseline), ('new', decide)]
        results = {name: timed(fn,gates,output,initial)
                   for name, fn in (methods if k % 2 == 0 else methods[::-1])}
        probe = timed(diagnostic,gates,output,initial)
        if probe['label'] not in ('TIMEOUT', 'ERROR'):
            probe.update(json.loads(probe['route']))
        p = truth(gates,output,initial)
        if n == 10:
            assert p == reference(gates,output,initial)[0]
        if form == 'original':
            originals[key] = p
        else:
            assert p == originals[key]
        actual = 'NO' if p <= Fraction(1,3) else 'YES' if p >= Fraction(2,3) else 'GAP'
        for result in [*results.values(), probe]:
            checked(result,p,actual)
        print(json.dumps(dict(key=key,n=n,kind=kind,form=form,gates=len(gates),actual=actual,
                              truth=p,**results,probe=probe),default=str),flush=True)


def selftest():
    rng = Random(73)
    for _ in range(160):
        n = rng.randrange(4,8)
        word = [rng.randrange(3) for j in range(n*2)]
        expected = []
        for j in range(len(word)):
            k = 0
            while j+k < len(word) and word[k] == word[j+k]:
                k += 1
            expected.append(k)
        assert prefix_matches(word) == [0]+expected[1:]
        gates = random_circuit(n, rng.randrange(6,50), rng)
        o, initial = rng.randrange(n), rng.randrange(1 << n)
        p = truth(gates, o, initial)
        assert outgoing(gates, initial, o) == p
        for gs in (gates, reorder(gates,rng)):
            r = transport(gs, o, initial)
            assert r.lower <= p <= r.upper
        i = rng.randrange(1,len(gates))
        from cancellation_geometry_v72 import amplitude_mass
        m = amplitude_mass(gates[:i], initial, initial)
        q = outgoing(gates[i:], initial, o)
        assert projected_mass(m,q) <= p <= 1-projected_mass(m,1-q)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--selftest',action='store_true')
    if parser.parse_args().selftest:
        selftest()
    else:
        run()
