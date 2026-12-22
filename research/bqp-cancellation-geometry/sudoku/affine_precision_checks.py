"""Finite checks for affine_precision.md. Run from bqp-cancellation-geometry."""
from fractions import Fraction
from itertools import product
from random import Random

from .rank_bridge import ONE, ZERO, _fit, _system, certify


def parity(p, x):
    return sum((m & x) == m for m in p) & 1


def coeffs(values):
    """Integer multilinear coefficients by subset inversion."""
    a = list(values)
    for j in range((len(a)-1).bit_length()):
        bit = 1 << j
        for m in range(len(a)):
            if m & bit:
                a[m] -= a[m ^ bit]
    return a


def degree(values, r):
    return max((m.bit_count() for m, c in enumerate(coeffs(values))
                if c % (2 << r)), default=-1)


def degree_checks():
    rng = Random(723)
    for trial in range(200):
        n = 8
        linear = [0]+[1 << j for j in range(n)]
        quad = [m for m in range(1 << n) if m.bit_count() <= 2]

        def choose(masks):
            return frozenset(m for m in masks if rng.getrandbits(1))

        k = trial % 5
        affine = [choose(linear) for _ in range(k)]
        phase = choose(quad)
        flat = [int(all(parity(a, x) for a in affine)) for x in range(1 << n)]
        signed = [v*(-1)**parity(phase, x) for x, v in enumerate(flat)]
        for r in range(4):
            assert degree(flat, r) <= k+r
            assert degree(signed, r) <= k+2*r
    print("200 modular degree tests at four precisions passed")


def modular_stars():
    # Fourier coefficients of singleton illegal stars, a basis of all local
    # functions vanishing on legal stars. Store 1, omega, omega^2 as pairs.
    roots = [(1, 0), (0, 1), (-1, -1)]
    stars = list(product(range(3), repeat=4))
    count = 0
    for b in range(3):
        for y in stars:
            demand = (y[0]-y[1]+y[2]-y[3]) % 3
            if demand == b:
                continue
            for tail in product(range(3), repeat=3):
                dot = sum(i*j for i, j in zip(tail, y[1:]))
                for modulus in (2, 4, 8, 16, 32):
                    inv = pow(len(stars), -1, modulus)
                    values = [roots[(-dot+(b-demand)*s) % 3] for s in range(3)]
                    assert all((inv*sum(c)) % modulus == 0 for c in zip(*values))
                    count += 1
    print("Local character cancellations:", count)


def gradient_checks():
    # Independent small example for the deletion argument. On the 4-cube,
    # test every selection of up to two labels with separated centers.
    vertices = list(range(16))
    edges = [(v, v ^ (1 << j)) for v in vertices for j in range(4)
             if v < v ^ (1 << j)]
    parent = {v: v & (v-1) for v in vertices[1:]}
    columns = {e: i for i, e in enumerate(edges)}

    def signature(label):
        # Remove the unique gradient matching the spanning tree edges.
        potential = [0]
        for v in vertices[1:]:
            u = parent[v]
            potential.append((potential[u]-label[columns[u, v]]) % 3)
        return tuple((value-potential[u]+potential[v]) % 3
                     for value, (u, v) in zip(label, edges))

    labels = {}
    seen = {signature([0]*len(edges))}
    for v in vertices:
        incident = [i for i, e in enumerate(edges) if v in e]
        signs = [1 if edges[i][0] == v else -1 for i in incident]
        reps = {}
        for coeff in product(range(3), repeat=4):
            key = tuple((x-s*coeff[0]*signs[0]) % 3 for x, s in zip(coeff, signs))
            if any(key) and (key not in reps or sum(x != 0 for x in coeff) == 1):
                reps[key] = coeff
        assert len(reps) == 26
        labels[v] = []
        for coeff in reps.values():
            if sum(x != 0 for x in coeff) == 1:
                j = next(j for j, x in enumerate(coeff) if x)
                if signs[j] != 1:
                    continue
            label = [0]*len(edges)
            for i, x in zip(incident, coeff):
                label[i] = x
            sig = signature(label)
            assert sig not in seen
            seen.add(sig)
            labels[v].append(sig)
    assert len(seen) == 1+16*26-2*len(edges)
    for v in vertices:
        for u in vertices[:v]:
            if (v ^ u).bit_count() >= 3:
                for a, b in product(labels[v], labels[u]):
                    sig = tuple((x+y) % 3 for x, y in zip(a, b))
                    assert sig not in seen
                    seen.add(sig)
    print("Distinct gradient cosets through two separated centers:", len(seen))


def patterns():
    # Verify the triangular interpolation, including nonuniform overlap.
    rng = Random(930)
    for _ in range(200):
        rows = {rng.randrange(1, 1 << 14) for _ in range(80)}
        use = []

        def interpolation(s):
            return sum(s & t == t for t in use) % 2

        for s in sorted(rows, key=int.bit_count):
            if not interpolation(s):
                use.append(s)
        assert all(interpolation(s) for s in rows)
        assert interpolation(0) == 0
    print("200 support pattern interpolations passed")


def forced_fit(layers):
    """Build a specified list with large unavoidable dyadic precision."""
    assert layers > 0 and layers & (layers-1) == 0
    width = (4*layers-1).bit_length()
    n = 1 + width + 4*layers
    bit = frozenset([1])
    checks = (ONE ^ bit, bit)
    terms = []

    def add(*addresses):
        pts = frozenset(addresses)
        origin = min(pts)
        assert all(x ^ y ^ origin in pts for x in pts for y in pts)
        # Generate the orthogonal complement and keep independent equations.
        basis = {}
        for mask in range(1, 1 << width):
            if any(((x ^ origin) & mask).bit_count() % 2 for x in pts):
                continue
            while mask:
                j = mask.bit_length()-1
                if j not in basis:
                    basis[j] = mask
                    break
                mask ^= basis[j]
        assert 1 << (width-len(basis)) == len(pts)
        equations = []
        for mask in basis.values():
            p = frozenset(2 << j for j in range(width) if mask >> j & 1)
            equations.append(p ^ ONE if (origin & mask).bit_count() & 1 else p)
        terms.append((0, ZERO, tuple(equations)))

    z_indices = []
    for i in range(layers):
        a = 4*i
        b = a + (1 if i % 2 == 0 else 2)
        c = a+3
        d = a + (2 if i % 2 == 0 else 1)
        z_indices.append(len(terms))
        if i+1 < layers:
            add(a, b, a+4, b+4)
        else:
            add(a, b)
        add(b, c)
        add(c, a)
        add(d)
    terms.append((1, ZERO, ()))
    return n, checks, terms, z_indices


def precision_checks():
    for layers in (1, 2, 4, 8, 16, 32):
        n, checks, terms, indices = forced_fit(layers)
        features = [(checks[i], q, frozenset(s)) for i, q, s in terms]
        upper, a = _fit(_system((1 << n)-1, checks, features, False))
        assert upper == 0
        z = Fraction(0)
        for j, i in enumerate(indices, 1):
            z = (1-z)/2
            assert a[i] == z and z.denominator == 1 << j
        assert certify(n, checks, phases=(), supported=terms).upper == 0
        # The same input admits a simpler list. Precision is forced only
        # for the specified list, not by the contradictory checks alone.
        assert certify(n, checks).upper == 0
        print("layers, bits, terms, denominator:", layers, n, len(terms), z.denominator)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    degree_checks()
    modular_stars()
    gradient_checks()
    patterns()
    precision_checks()
