"""Exact arithmetic checks for the YES-certificate obstruction."""
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import parity, reference
from yes_phase_certificate import acceptance, block_bias, gated_coins


def block_bit(x,k,m):
    mask = (1 << k)-1
    return sum((x >> (k*j)) & mask == mask for j in range(m)) % 2


def phase_values(k,m,monomials):
    return [(-1)**(sum((x & v)==v for v in monomials) % 2) for x in range(1 << (k*m))]


def gate_checks():
    for k,m,r in ((2,1,2),(2,2,2),(2,1,3),(3,1,2),(3,2,2),(4,1,3)):
        g,out = gated_coins(k,m,r)
        assert len(g)==(2*k-1)*m*r+r
        p = acceptance(k,m,r)
        assert reference(g,out)[0] == p > Fraction(3,4)
        assert (1+block_bias(k,m))/2 <= p
    print('Six native gate lists matched the exact statevector and the nonlinear lower certificate.')


def correlation_checks():
    rng = Random(538)
    total = 0
    for k,m in ((2,3),(3,2),(4,2)):
        n = k*m
        terms = [sum(1<<j for j in subset)
                 for degree in range(k) for subset in combinations(range(n),degree)]
        examples = (range(1<<len(terms)) if k==2 else
                    [rng.getrandbits(len(terms)) for _ in range(80)])
        signs = [(-1)**block_bit(x,k,m) for x in range(1<<n)]
        b = block_bias(k,m)
        assert Fraction(sum(signs),len(signs)) == b
        for choice in examples:
            phi = phase_values(k,m,[v for j,v in enumerate(terms) if choice>>j & 1])
            c = Fraction(sum(s*t for s,t in zip(signs,phi)),len(signs))
            assert abs(c)**(1<<k) <= b
            mu = Fraction(sum(phi),len(phi))
            cond = Fraction(sum(t for s,t in zip(signs,phi) if s==-1), signs.count(-1))
            assert (cond-mu)*(1-b)==b*mu-c
            total += 1
    print(total,'low-degree correlations and conditional means checked exactly.')


def parity_checks():
    for m in (1,2,3,4):
        n = 2*m
        reject = [x for x in range(1<<n) if block_bit(x,2,m)]
        biases = [abs(Fraction(sum((-1)**parity(x&s) for x in reject),len(reject)))
                  for s in range(1,1<<n)]
        assert set(biases)=={Fraction(1,(1<<m)-1)}
    print('All nonconstant parity biases on one rejecting block checked through eight seed bits.')


if __name__=='__main__':
    gate_checks()
    correlation_checks()
    parity_checks()
