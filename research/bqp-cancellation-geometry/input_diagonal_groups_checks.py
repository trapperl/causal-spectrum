"""Native gate families and checks for globally constrained Pauli path sums."""
from fractions import Fraction
from math import prod
from random import Random

from bqp_experiment_v5 import reference
from input_diagonal_groups import (analyze, bucket_gap, compile_history, contract,
                                   signed_equations, transfer, value_of)


def diagonal(controls):
    word = (('CX','CCX')[len(controls)-2],*controls)
    return [('H',controls[-1]),word,('H',controls[-1])]


def banks(m, private=False, links=False, guard=False, flip=False):
    n = 1+(3 if private else 2)*m
    gates = [('H',i) for i in range(n)]
    for i in range(m):
        c = 1+2*m+i if private else 0
        gates.extend(diagonal((c,1+2*i,2+2*i)))
    if links:
        assert private
        for i in range(m):
            for j in range(m):
                if i != j:
                    gates.extend(diagonal((1+2*m+i,1+2*j)))
    gates.extend(('H',i) for i in range(1,1+2*m))
    for i in range(m):
        gates.extend(diagonal((0,1+2*i,2+2*i)))
    gates.append(('H',0))
    out = 0
    if guard:
        gates.extend([('H',n),('CCX',n,0,n+1)])
        out = n+1
    if flip:
        gates.append(('X',out))
    return gates,out


def local_checks():
    for a in range(8):
        for t in range(8):
            total = sum((-1)**((x == 7) ^ ((x^a) == 7) ^ ((x&t).bit_count() % 2))
                        for x in range(8))
            assert 4*transfer(a | (t << 3)) == total
    assert signed_equations({3},[2],2) == [(2,0)]


def direct_probability(gates, output):
    factors,sign,end = compile_history(gates, output)
    total = 0
    for x in range(1 << (3*len(factors))):
        if any(value_of(f,x) for f in end):
            continue
        weight = (-1)**(sum(x&m == m for m in sign)%2)
        for gate in factors:
            weight *= transfer(sum(value_of(f,x) << i for i,f in enumerate(gate)))
        total += weight
    return (1-Fraction(total,1 << len(factors)))/2


def random_checks():
    rng = Random(24091)
    for trial in range(200):
        wires = rng.sample(range(16),5)
        gates = [('H',i) for i in wires if rng.randrange(2)]
        for _ in range(rng.randrange(5,25)):
            op,k = rng.choice([('H',1),('H',1),('X',1),('CNOT',2),('TOFFOLI',3)])
            gates.append((op,*rng.sample(wires,k)))
        output = rng.choice(wires)
        truth = reference(gates,output)[0]
        result = analyze(gates,output,256)
        if result.probability is None:
            result = analyze(gates,output,1 << result.rank)
        assert result.probability == truth
        if trial < 65 and len(compile_history(gates,output)[0]) <= 4:
            assert direct_probability(gates,output) == truth
    for _ in range(80):
        n = rng.randrange(2,8)
        block = (1 << n)-1
        sign = {rng.randrange(1,block+1) for _ in range(4)}
        sign = {m for m in sign if m.bit_count() <= 2}
        factors = []
        for _ in range(3):
            axes = rng.sample(range(1,block+1),2)
            row = tuple(rng.randrange(-2,3) for _ in range(4))
            factors.append((axes,row))
        total = sum((-1)**(sum(x&m == m for m in sign)%2)
                    *prod(row[sum(((x&a).bit_count()%2) << i for i,a in enumerate(axes))]
                          for axes,row in factors) for x in range(block+1))
        assert bucket_gap(sign,factors,block,1 << n) == total
        assert contract(sign,factors,n,1 << n)[0] == total


def families():
    for m in (1,2,3,8,20):
        g,o = banks(m)
        r = analyze(g,o,1)
        assert r.rank == 0 and r.probability == (1-Fraction(1,2**m))/2
        for links in (False,True):
            for flip in (False,True):
                g,o = banks(m,private=True,links=links,guard=True,flip=flip)
                truth = (1-Fraction(3,4)**m)/4
                if flip:
                    truth = 1-truth
                r = analyze(g,o,64)
                if links and m >= 8:
                    assert r.probability is None and r.rank == 2*m+1
                else:
                    assert r.probability == truth
                if m <= 3:
                    assert reference(g,o)[0] == truth
                if not links:
                    assert analyze(g,o,8).probability == truth


def archived_slice():
    import json
    from pathlib import Path
    from unittest.mock import patch
    from shared_value_messages import decide
    data = json.loads(Path(__file__).with_name('combined_lift_witness.json').read_text())
    output = data['source_output']
    suffix = data['source_gates'][49:]
    assert len(suffix) == 45
    for flip in (False,True):
        gates = suffix + ([('X',output)] if flip else [])
        truth = Fraction(1 if flip else 3,4)
        with (patch('shared_value_messages.diagonal_history',return_value=None),
              patch('shared_value_messages.sparse_history_cuts',return_value=None)):
            assert decide(gates,output).label == 'UNRESOLVED'
        cert = decide(gates,output)
        assert cert.method == 'input-diagonal signed history sum'
        assert cert.lower == cert.upper == reference(gates,output)[0] == truth


if __name__ == '__main__':
    local_checks()
    random_checks()
    families()
    archived_slice()
    print('64 local transfers, 200 native circuits, 80 signed sums and both bank families passed.')
