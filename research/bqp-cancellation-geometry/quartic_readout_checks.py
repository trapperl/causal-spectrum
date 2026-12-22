"""Direct gate simulations and exact controls for the quartic-readout proof."""
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import bitlist, reference
from cancellation_geometry_v9 import mul
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v45 import layout, monomial_oracle
from cancellation_geometry_v46 import random_chart
from quartic_readout import solve, solve_phases


def gates_for(n, first, second, mask, offset=False):
    wires = [b.bit_length()-1 for b in bitlist(mask)]
    return layout(n, monomial_oracle(n, sorted(first)), monomial_oracle(n, sorted(second)), wires, offset)


def paired_family(m):
    width = m+2
    x = [1 << i for i in range(width)]
    y = [v << width for v in x]
    first = {a|b for a,b in zip(x,y)}
    first.update(y[i]|y[i+1]|y[i+2] for i in range(0,width-2,3))
    second = {y[0]|x[0]} | {y[0]|x[1]|x[i]|y[i] for i in range(2,width)}
    return 2*width, first, second, y[0]


def run():
    for m in (1,2,5,10):
        for flip in (False, True):
            g,o = gates_for(*paired_family(m), offset=flip)
            ans = solve(g,o,max_k=1,max_d=0)
            p = (1-Fraction(1, 1 << m))/4
            assert ans.probability == (1-p if flip else p)
            assert len(ans.masks) == 1 and ans.quadratic_sums <= 4
            if m <= 2:
                assert ans.probability == reference(g,o)[0]
            print('paired', m, 'complement', flip, 'probability', ans.probability,
                  'd', ans.max_difference_dimension, 'sums', ans.quadratic_sums)

    # A dense change of basis hides two disjoint three-factor products.
    # The one-mask search must decline before the two-mask route can run.
    n = 7
    masks, _ = random_chart(6, Random(411))
    forms = [set(bitlist(mask)) for mask in masks]
    cubic = mul(mul(forms[0], forms[1]), forms[2]) ^ mul(mul(forms[3], forms[4]), forms[5])
    s = 1 << 6
    second = {s|term for term in cubic}
    first = {7, 56, 65, 34, 20}
    g,o = gates_for(n, first, second, s)
    try:
        solve_phases(first, second, n, s, max_k=1)
    except Unsupported:
        pass
    else:
        raise AssertionError('expected selector budget exhaustion')
    ans = solve(g,o,max_k=2)
    assert ans.probability == reference(g,o)[0] and len(ans.masks)==2
    assert any(mask.bit_count()>1 for mask in ans.masks)
    print('two hidden checks', ans)

    rng = Random(773)
    count = 0
    for n in (4,5,6):
        powers = [1 << i for i in range(n)]
        terms = [sum(c) for k in range(1,5) for c in combinations(powers,k)]
        for i in range(12):
            first = {t for t in terms if t.bit_count() <= 3 and rng.random()<0.18}
            second = {t for t in terms if rng.random()<0.2}
            g,o = gates_for(n,first,second,rng.randrange(1,1<<n),i%2)
            assert solve(g,o,max_k=3).probability == reference(g,o)[0]
            count += 1
    print('exact gate simulation comparisons', count+5)


if __name__ == '__main__':
    run()
