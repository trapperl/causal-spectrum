"""Check the conditioning barrier and both gate-side uniformity certificates."""
from collections import Counter
from fractions import Fraction
from random import Random

from affine_conditioning_barrier import acceptance, lift
from bqp_experiment_v5 import reference
from cancellation_geometry_v9 import value
from fair_seed_interface import private_rank_bound, reduce_interface, uniform_law
from shared_value_messages import decide


def distribution(polys, inputs):
    return Counter(sum(value(p, x) << j for j, p in enumerate(polys)) for x in inputs)


def check_laws():
    rng = Random(893)
    mons = [i for i in range(32) if i.bit_count() <= 2]
    for _ in range(200):
        polys = [{m for m in mons if rng.randrange(5) == 0} for _ in range(rng.randrange(1, 5))]
        counts = distribution(polys, range(32))
        law = uniform_law(polys)
        if law is not None:
            origin, directions = law
            image = {origin}
            for v in directions:
                image |= {x ^ v for x in image}
            assert set(counts) == image and len(set(counts.values())) == 1
        for radius in (Fraction(1, 8), Fraction(1, 4)):
            if private_rank_bound(polys, radius):
                states = 1 << len(polys)
                tv = sum(abs(Fraction(counts[j], 32)-Fraction(1, states)) for j in range(states))/2
                assert tv <= radius
    # The shift 111 is hidden among nonlinear coordinates.
    f = {3, 5, 6, 2, 1}
    assert uniform_law([f, f ^ {0}]) == (2, [3])
    assert uniform_law([{1, 6}, {1}]) is None  # fair marginals, biased joint parity
    assert uniform_law([{1}, {2}, {4, 3}]) is None  # sufficient, even bijections can decline
    # Prefix/suffix boundary, affine dependence, constant offset and sparse labels.
    g = [('H', 1000), ('H', 0), ('H', 3), ('CX', 1000, 4), ('CCX', 0, 3, 4),
         ('CX', 4, 5), ('X', 5), ('CX', 1000, 7), ('CX', 1000, 7), ('CCX', 4, 5, 6)]
    info = reduce_interface(g, 6)
    assert info is not None and info.error == 0 and len(info.fair_wires) == 1
    assert info.enumerate(6, 2).lower == reference(g, 6)[0] == 0
    assert reduce_interface([('H', 0), ('CX', 0, 1), ('H', 1)], 1) is None


def check_restrictions():
    # Two blocks of two products plus one linear pad each, 10 raw bits.
    polys = [{1 << i, 3 << (i+1), 3 << (i+3)} for i in (0, 5)]
    codes = [sum(value(p, x) << j for j, p in enumerate(polys)) for x in range(1024)]
    assert len(set(Counter(codes).values())) == 1
    for mask in range(1, 1024):
        counts = [Counter(), Counter()]
        for x, y in enumerate(codes):
            counts[(x & mask).bit_count() % 2][y] += 1
        for row in counts:
            tv = sum(abs(Fraction(row[y], 512) - Fraction(1, 4)) for y in range(4))/2
            assert tv**2 <= Fraction(3, 16)  # (2^r-1)*2^(2k-2m)/4


def shared_quadratic(r, m, flip):
    first = 2+2*m*r
    g = [('H', q) for q in range(first)]
    for j in range(r):
        t = first+j
        g.append(('CCX', 0, 1, t))
        for i in range(m):
            a = 2 + 2*(j*m+i)
            g.append(('CCX', a, a+1, t))
    acc = first
    for j in range(1, r):
        t = first+r+j
        g.append(('CCX', acc, first+j, t))
        acc = t
    if flip:
        g.append(('X', acc))
    return g, acc


def check_entries():
    assert acceptance(Fraction(1, 3)) == Fraction(23, 72)
    assert acceptance(Fraction(2, 3)) == Fraction(49, 72)
    for flip in (False, True):
        source = [('H', 4), ('H', 8), ('CCX', 4, 8, 2)] + [('X', 2)]*flip
        g, out = lift(source, 2, 32)
        info = reduce_interface(g, out)
        cert = decide(g, out)
        assert info.error == 0 and len(info.fair_wires) == 9
        assert cert.lower == cert.upper == acceptance(reference(source, 2)[0])
        print(f'{len(g)} gates: 585 raw seeds -> 9, exact {cert.lower}')
        g, out = shared_quadratic(6, 6, flip)
        info = reduce_interface(g, out)
        assert info.error == Fraction(1, 16)
        cert = decide(g, out)
        a = Fraction(1, 2**6)
        p = (3*((1-a)/2)**6 + ((1+a)/2)**6)/4
        if flip:
            p = 1-p
        assert cert.lower <= p <= cert.upper and cert.label == ('YES' if flip else 'NO')
        print(f'74 fair seeds -> 6 correlated bits within 1/16 of uniform: {cert.label} {cert.lower, cert.upper}')
    # Directly simulate the raw wrapper at small size, independently of the rewrite.
    for s in ([], [('X', 0)]):
        g, out = lift(s, 0, 1)
        assert reference(g, out)[0] == acceptance(reference(s, 0)[0])
    # Arbitrary classical suffix, not necessarily an AND.
    rng = Random(229)
    for _ in range(40):
        g, out = shared_quadratic(2, 1, False)
        g.pop()
        interface = [6, 7, 8, 9]
        for _ in range(6):
            g.append(('CCX', *rng.sample(interface, 3)))
        out = rng.choice(interface)
        cert = decide(g, out)
        assert cert.lower <= reference(g, out)[0] <= cert.upper


if __name__ == '__main__':
    check_laws()
    check_restrictions()
    check_entries()
