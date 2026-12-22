"""Small checks for checkpoint_cost.md. Requires NumPy and SciPy.

Use exact rational decisions for greedy history, floating-point matched
primal and dual certificates for the convex costs. No solver changes.
"""
from itertools import combinations
from math import sqrt
from random import Random

import numpy as np
from scipy.optimize import minimize, nnls

from .greedy_history_checks import flats, scorer

TOL = 2e-6
ETA = 1/3


def dictionary(n, checks):
    return [v for v in flats(n)
            if any(all(not bit or x in g for x, bit in enumerate(v))
                   for g in checks)]


def path(n, checks):
    size = 1 << n
    legal = dictionary(n, checks)
    cols, errors = [], []
    while True:
        rho, gain = scorer(cols, size)
        errors.append(rho*size)
        if not rho:
            return legal, cols, errors
        best = max(legal, key=gain)
        assert gain(best) > 0
        cols.append(best)


def unit_cols(a):
    norms = np.linalg.norm(a, axis=0)
    keep = norms > 1e-9
    return a[:, keep]/norms[keep]


def complement(selected, size):
    if not selected:
        return np.eye(size)
    q, _ = np.linalg.qr(np.array(selected, dtype=float).T)
    return np.eye(size)-q@q.T


def cost(e, D):
    # Maximize <e,z> - eta ||z|| subject to ||D^T z||_infty <= 1.
    # Independently build a feasible primal point from the binding columns.
    mat = np.vstack((D.T, -D.T))
    res = minimize(lambda z: ETA*np.linalg.norm(z)-e@z, e.copy(),
                   jac=lambda z: ETA*z/np.linalg.norm(z)-e,
                   constraints=[dict(type="ineq", fun=lambda z: 1-mat@z,
                                     jac=lambda z: -mat)],
                   method="SLSQP", options=dict(ftol=1e-13, maxiter=500))
    assert res.success, res.message
    z = res.x/max(1, (mat@res.x).max())
    lower = e@z-ETA*np.linalg.norm(z)
    active = mat[mat@z > 1-1e-6].T
    a, err = nnls(active, e-ETA*z/np.linalg.norm(z))
    assert err < TOL
    assert np.linalg.norm(e-active@a) <= ETA+TOL
    assert abs(a.sum()-lower) < TOL
    return lower


def test_history():
    # Nine pairwise products of the two length-three odd lists, on 4 bits.
    def flags(x):
        a, b = x & 1, (x >> 1) & 1
        return a, b, 1 ^ a ^ b

    checks = [{x for x in range(16) if flags(x)[i] and flags(x >> 2)[j]}
              for i in range(3) for j in range(3)]
    legal, cols, errors = path(4, checks)
    raw = unit_cols(np.asarray(flats(4), dtype=float).T)
    named = unit_cols(np.asarray(legal, dtype=float).T)
    s = 0
    rng = np.random.default_rng(13)
    marks = tests = 0
    while errors[s] >= 1:
        marks += 1
        u = float(errors[s])
        Q = complement(cols[:s], 16)
        e = Q@np.ones(16)/sqrt(u)
        assert abs(e@e-1) < TOL
        last = next(t for t in range(s+1, len(errors)) if 9*errors[t] <= errors[s])
        boundary = next(t for t in range(s+1, len(errors))
                        if 2*errors[t] <= errors[s] or errors[t] < 1)
        for projected in (False, True):
            D = unit_cols(Q@named) if projected else Q@raw
            price = cost(e, D)
            assert price >= 1-ETA-TOL
            for t in range(s, boundary):
                V = complement(cols[:t], 16)
                f = V@np.ones(16)/sqrt(float(errors[t]))
                atoms = unit_cols(V@named)
                gain = float(1-errors[t+1]/errors[t])
                assert abs(gain-max(abs(f@atoms))**2) < TOL
                h = atoms if projected else raw
                for z in [f]+[f+V@rng.normal(size=16)/3 for _ in range(10)]:
                    z = z/np.linalg.norm(z)
                    ratio = sqrt(float(errors[t]/errors[s]))
                    assert (price*max(abs(z@h))+ETA+TOL >= ratio*abs(z@f))
                    tests += 1
            future = Q@unit_cols(np.asarray(cols[s:last], dtype=float).T)
            if projected:
                future = unit_cols(future)
            G = future.T@future
            x = np.linalg.solve(G, future.T@e)
            assert np.linalg.norm(e-future@x) <= ETA+TOL
            assert price <= np.linalg.norm(x, 1)+TOL
            assert np.linalg.norm(x, 1)**2 <= len(x)/np.linalg.eigvalsh(G)[0]+TOL
        s = boundary
    print("Halving starts:", marks, "directional comparisons:", tests)


def test_padding():
    checks = [{0, 1}, {0, 2}, {0, 3}]
    _, old, errors = path(2, checks)
    # Exhaustively compare all legal columns with one and two unused bits.
    for k in (1, 2):
        h = 1 << k
        lifted = [{x for x in range(4*h) if x//h in g} for g in checks]
        _, new, vals = path(2+k, lifted)
        assert vals == [h*v for v in errors]
        assert new == [tuple(z for z in v for _ in range(h)) for v in old]
    print("Padding comparisons passed")


def test_compression():
    # A small graph over x=(i,u) with i and u one bit each. The two
    # directions have different slopes. Test the geometry and containment,
    # not the asymptotic probability estimate, on this small cube.
    rng = Random(17)
    pairs = list(combinations(range(4), 2))
    q = 2
    target = []
    rows = []
    normals = []
    for x in range(4):
        y0 = (x >> 1)*(x & 1)
        start = 16*x+4*y0
        target.append(start)
        rows.extend([[start+j] for j in (1, 2, 3)])
        for j in range(q):
            cell = [y for y in range(4) if (y ^ y0).bit_length() == j+1]
            p = rng.choice(pairs)
            for cats in (p, set(range(4))-set(p)):
                rows.append([16*x+4*y+c for y in cell for c in cats])
            for y in cell:
                normals.append((16*x+4*y+p[0], 16*x+4*y+p[1]))
    assert len(rows) == 4*(3+2*q)
    assert sorted(target+sum(rows, [])) == list(range(64))
    vectors = [tuple(int(x in row) for x in range(64)) for row in rows]
    Q = complement(vectors, 64)
    assert np.allclose(Q@np.ones(64), [int(x in target) for x in range(64)])
    for i, j in normals:
        v = np.eye(64)[i]-np.eye(64)[j]
        assert np.allclose(Q@v, v)
    for p in (128, 256, 512):
        k = (p**10-1).bit_length()
        M = 1 << k
        d = 4*p+k
        assert M*M*2**d < 2**(6*p)
        assert M > 72*3*(d+2)**2
        assert (2**(2*p))*M < 2**(3*p)
    print("Compressed span, residual, directions and parameter checks passed")


if __name__ == "__main__":
    test_padding()
    test_compression()
    test_history()
