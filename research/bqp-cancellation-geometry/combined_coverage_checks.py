"""Verify the two-layer joint abstention family against the frozen public entry points."""
from fractions import Fraction
from itertools import combinations
from math import comb, prod
from random import Random
from unittest.mock import patch

from bqp_experiment_v5 import cancel_involutions, cone, decision_polynomial, phase_gates, reference
from paired_disagreement_families import coupled
from paired_disagreements import analyze
from shared_value_messages import decide, prepare


def graph(r):
    hubs = list(combinations(range(r), 2))
    added = [(hub, r+i) for i, pair in enumerate(hubs) for hub in pair]
    return r+len(hubs), hubs+added


def exact_probability(r):
    """Sum auxiliary site labels, then group hub labels by their four multiplicities."""
    weights = (4, 4, 4, -8)

    def sign(a, b):
        return (-1)**((a & b).bit_count() % 2)

    kernel = [[sign(a,b)*sum(w*sign(a ^ b,c) for c,w in enumerate(weights))
               for b in range(4)] for a in range(4)]
    amplitude_numerator = 0
    for a in range(r+1):
        for b in range(r-a+1):
            for c in range(r-a-b+1):
                counts = (a, b, c, r-a-b-c)
                term = comb(r,a)*comb(r-a,b)*comb(r-a-b,c)
                for i, n in enumerate(counts):
                    term *= weights[i]**n * kernel[i][i]**comb(n,2)
                    term *= prod(kernel[i][j]**(n*counts[j]) for j in range(i))
                amplitude_numerator += term
    m = r+comb(r,2)
    return Fraction(amplitude_numerator**2, 1 << (9*m))


def first_layer(gates, out, m):
    kept = cone(cancel_involutions(gates), out)
    stream = phase_gates(kept+[('Z',out)]+kept[::-1])
    last = {gate[1]:i for i,gate in enumerate(stream) if gate[0] == 'H'}
    first = {}
    width = 0
    for i, gate in enumerate(stream):
        if gate[0] == 'H' and i < last[gate[1]]:
            first.setdefault(gate[1], 1 << width)
            width += 1
    phase, axes, _ = decision_polynomial(gates, out)
    assert axes.bit_count() == width
    return phase, axes, [first[q] for q in range(3*m)]


def cut_witness(order, hubs, satellites):
    """Extract an identity submatrix from the crossing terms of any supplied order."""
    where = {v:i for i,v in enumerate(order)}
    sorted_hubs = sorted(hubs, key=where.get)
    half = len(hubs)//2
    cut = where[sorted_hubs[half-1]]
    early, late = [], []
    for a,b in zip(sorted_hubs[:half], sorted_hubs[half:]):
        v = satellites[frozenset((a,b))]
        if where[v] <= cut:
            early.append((v,b))
        else:
            late.append((a,v))
    return max((early,late), key=len)


def structure(r, flip):
    m, edges = graph(r)
    gates, out = coupled(m, edges, flip=flip)
    phase, axes, bits = first_layer(gates, out, m)
    central = bits[::3]
    active = sum(bits)
    projected = {t for t in phase if t & ~active == 0}
    triples = {sum(bits[i:i+3]) for i in range(0,3*m,3)}
    quadratic = {central[i] | central[j] for i,j in edges}
    assert projected == triples | quadratic
    if r <= 3:
        assert prepare(phase, axes).max_pins >= r
        for q in bits:
            assert prepare({t & ~q for t in phase}, axes ^ q).max_pins >= r-1
    satellites = {frozenset((central[i],central[j])):central[r+k]
                  for k,(i,j) in enumerate(combinations(range(r),2))}
    rng = Random(r)
    order = central.copy()
    for _ in range(50):
        rng.shuffle(order)
        pairs = cut_witness(order, central[:r], satellites)
        assert len(pairs) >= (r//2+1)//2
        assert all(((a | b) in quadratic) == (i == j)
                   for i,(a,_) in enumerate(pairs) for j,(_,b) in enumerate(pairs))


def main():
    for r in (2,3,4,6):
        m, edges = graph(r)
        p = exact_probability(r)
        assert p <= Fraction(25,32)**m
        for flip in (False,True):
            structure(r, flip)
            gates, out = coupled(m, edges, flip=flip)
            truth = 1-p if flip else p
            if r == 2:
                assert reference(gates,out)[0] == truth
            # Replay the historical dispatcher before the site-count route was added.
            with (patch('shared_value_messages.site_counts', return_value=None),
                  patch('shared_value_messages.output_pattern', return_value=None),
                  patch('shared_value_messages.diagonal_history', return_value=None),
                  patch('shared_value_messages.sparse_history_cuts', return_value=None)):
                default = decide(gates,out)
            paired = analyze(gates,out).certificate
            assert (default.lower, default.upper) == (0,1)
            if r == 6:
                assert (paired.lower, paired.upper) == (0,1)
            else:
                assert paired.lower == paired.upper == truth
            print(f'r={r}, sites={m}, gates={len(gates)}, p={float(truth):.12g}, '
                  f'default={default.label}, paired={paired.label}', flush=True)


if __name__ == '__main__':
    main()
