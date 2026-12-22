"""Check signed and unsigned backward history sums on quadratic Boolean readouts."""
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import local_rotation, reference
from cancellation_geometry_v16 import quadratic_gap
from output_pattern_evidence import forced_fair
from shared_value_messages import decide


def surviving_masses(n, edges, linear):
    # All edge histories have denominator 2^|E|. Keep both the signed
    # multiplicity and the number of paths, even if signs cancel in a bin.
    bins = {linear:(1,1)}
    for a,b in edges:
        following = {}
        for mask,(signed,count) in bins.items():
            z = 4 | ((mask >> a) & 1) | (((mask >> b) & 1) << 1)
            exponent, terms = local_rotation('CCX',0,z,3)
            assert exponent == 1
            for x,new_z,coefficient in terms:
                assert x == 0 and new_z & 4 and abs(coefficient) == 1
                key = mask & ~((1 << a) | (1 << b))
                key |= (new_z & 1) << a | ((new_z >> 1) & 1) << b
                old, paths = following.get(key,(0,0))
                following[key] = old + coefficient*signed, paths + count
        bins = following
    total, paths = bins.get(0,(0,0))
    return Fraction(total,1 << len(edges)), Fraction(paths,1 << len(edges))


def shift_checks():
    for shift in range(8):
        derivative = [(-1)**(int(x == 7) ^ int(x ^ shift == 7)) for x in range(8)]
        coefficients = [Fraction(sum(d*(-1)**((t & x).bit_count()%2)
                                     for x,d in enumerate(derivative)),8) for t in range(8)]
        support = {t for t,c in enumerate(coefficients) if c}
        if not shift:
            assert support == {0} and coefficients[0] == 1
            continue
        assert support == {t for t in range(8) if (t & shift).bit_count()%2 == 0}
        assert all(abs(coefficients[t]) == Fraction(1,2) for t in support)
        for x in range(8):
            assert sum(coefficients[t]*(-1)**((t & x).bit_count()%2) for t in support) == derivative[x]


def graph_checks():
    rng = Random(73)
    for n in range(3,9):
        possible = list(combinations(range(n),2))
        for _ in range(20):
            edges = [e for e in possible if rng.randrange(2)]
            active = sum(1 << q for q in {v for e in edges for v in e})
            linear = rng.randrange(1 << n) & active
            signed, absolute = surviving_masses(n,edges,linear)
            phase = {1 << a | 1 << b for a,b in edges}
            phase.update(1 << q for q in range(n) if linear >> q & 1)
            assert signed == Fraction(quadratic_gap(phase,(1 << n)-1),1 << n)
            assert absolute == Fraction(2)**(len(edges)-active.bit_count())
    for n in (3,7,11):
        edges = list(combinations(range(n),2))
        signed, absolute = surviving_masses(n,edges,0)
        assert signed == 0 and absolute == 1 << (len(edges)-n)
        g = [('H',i) for i in range(n)]+[('CCX',a,b,n) for a,b in edges]
        assert reference(g,n)[0] == Fraction(1,2)
        assert not forced_fair(g,n,split_once=True)
        print(f'{n} seeds, {len(edges)} edges: signed bias {signed}, unsigned mass {absolute}')

    for n in (3,7,11):
        g = [('H',i) for i in range(2*n)]
        for start,flag in ((0,2*n),(n,2*n+1)):
            g.extend(('CCX',a,b,flag) for a,b in combinations(range(start,start+n),2))
        out = 2*n+2
        g.append(('CCX',2*n,2*n+1,out))
        for flip in (False, True):
            circuit = g+[('X',out)] if flip else g
            result = decide(circuit,out)
            truth = Fraction(3 if flip else 1,4)
            assert result.lower <= truth <= result.upper
            assert result.label == ('YES' if flip else 'NO')


if __name__ == '__main__':
    shift_checks()
    graph_checks()
