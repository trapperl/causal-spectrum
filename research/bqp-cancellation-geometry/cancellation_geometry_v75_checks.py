"""Frozen unfiltered direct-circuit panel and independent validation."""
import argparse
from fractions import Fraction
import json
from hashlib import sha256
from random import Random

import numpy as np
from bqp_experiment_v5 import random_circuit, reference
from cancellation_geometry_v69 import Certificate
from cancellation_geometry_v70_checks import truth, integer_state
from cancellation_geometry_v72_checks import timed, checked
from cancellation_geometry_v74 import decide as baseline
from cancellation_geometry_v75 import ONE, block_range, decide, probe, step


def cases():
    for n in (10,16,20):
        for kind in ('all-to-all','sparse H','local'):
            for j in range(6):
                key = f'cg75-direct-v1/{n}/{kind}/{j}'
                rng = Random(int.from_bytes(sha256(key.encode()).digest(),'big'))
                initial = rng.randrange(1 << n)
                output = rng.randrange(n)
                prep = (0,n//3,0,n//2,0,n//4)[j]
                gates = [('H',q) for q in rng.sample(range(n),prep)]
                depth = (2,2,6,6,12,12)[j]*n
                for _ in range(depth):
                    if kind == 'sparse H':
                        name,k = rng.choice([('X',1),('CX',2),('CCX',3)])
                        if rng.random() < 0.08:
                            name,k = 'H',1
                    else:
                        name,k = rng.choice([('X',1),('H',1),('CX',2),('CCX',3)])
                    sites = range(n)
                    if kind == 'local':
                        start = rng.randrange(n)
                        sites = [(start+d)%n for d in range(3)]
                    gates.append((name,*rng.sample(sites,k)))
                yield key,n,kind,gates,output,initial


def single(gates,output,initial):
    return probe(gates,output,initial,max_checks=1)


def diagnostic(gates,output,initial):
    evidence = {}
    result = probe(gates,output,initial,evidence=evidence)
    return Certificate(json.dumps(dict(method=result.method,**evidence),default=str),
                       result.lower,result.upper)


def run():
    for j,(key,n,kind,g,o,initial) in enumerate(cases()):
        methods = [('baseline',baseline),('integrated',decide)]
        answers = {name: timed(fn,g,o,initial) for name,fn in (methods if j%2==0 else methods[::-1])}
        for name,fn in [('parity',diagnostic),('one',single)]:
            answers[name] = timed(fn,g,o,initial)
        if answers['parity']['label'] not in ('TIMEOUT','ERROR'):
            witness = json.loads(answers['parity'].pop('route'))
            answers['parity']['route'] = witness.pop('method')
            answers['parity'].update(witness)
        p = truth(g,o,initial)
        if n==10:
            assert p == reference(g,o,initial)[0]
        actual = 'NO' if p<=Fraction(1,3) else 'YES' if p>=Fraction(2,3) else 'GAP'
        for result in answers.values():
            checked(result,p,actual)
        print(json.dumps(dict(key=key,n=n,kind=kind,gates=len(g),truth=p,actual=actual,
                              **answers),default=str),flush=True)


def selftest():
    rng = Random(750)
    for _ in range(100):
        n = rng.randrange(3,6)
        initial = rng.randrange(1<<n)
        o = rng.randrange(n)
        g = random_circuit(n,rng.randrange(3,32),rng)
        cut = rng.randrange(1,len(g))
        suffix = g[cut:]+[('X',n-1),('X',n-1)]
        op = {(0,1<<o):ONE}
        for gate in reversed(suffix):
            op = step(op,gate)
        # Verify the spectral bound on the entire sector, including superpositions.
        cols = []
        for z in range(1<<n):
            state,h = integer_state(suffix,o,z)
            cols.append(state.flatten()/np.sqrt(float(1<<h)))
        U = np.array(cols).T
        U = U[[b for b in range(1<<n) if b & (1<<o)]]
        masks = rng.sample(range(1,1<<n),2)
        for k in (1,2):
            checks = masks[:k]
            for bits in range(1<<k):
                keys = [b for b in range(1<<n)
                        if all((b&s).bit_count()%2 == ((bits>>j)&1) for j,s in enumerate(checks))]
                block = U[:,keys]
                eigenvalues = np.linalg.eigvalsh(block.T@block)
                low,high = block_range(op,checks,bits)
                assert float(low) <= eigenvalues[0]+1e-10
                assert float(high) >= eigenvalues[-1]-1e-10
        p = reference(g,o,initial)[0]
        for k in (1,2):
            ans = probe(g,o,initial,max_checks=k)
            assert ans.lower <= p <= ans.upper


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--selftest',action='store_true')
    if parser.parse_args().selftest:
        selftest()
    else:
        run()
