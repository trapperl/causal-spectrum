"""Exact finite checks for greedy_reach.md, without modifying the solver."""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from random import Random

from .xor_moments import linear


def block(k, roles, shift, extra):
    """Return a normal and signed flat columns spanning its orthogonal space."""
    m = 1 << (4*(k+1)-1).bit_length()
    p, q, t = roles
    w = [0]*(4*m)
    cols = []

    def pos(a, j, u):
        return m*a + ((4*j+u) ^ shift)

    for cat, sign in ((p, 1), (q, -1)):
        for j in range(k+1):
            d = 1 << (j % 2)
            x, y = pos(cat, j, 0), pos(cat, j, d)
            w[x] = w[y] = sign*(1 << j)
            cols.append({x: 1, y: -1})
            if j < k:
                cols.append({x: 1, y: 1, pos(cat, j+1, 0): -1,
                             pos(cat, j+1, d): -1})
        if extra:
            z = pos(cat, k, 3)
            w[z] = sign*(1 << k)
            cols.append({z: 1, pos(cat, k, 0): -1})
    anchor = pos(t, 0, 0)
    w[anchor] = 1
    cols.extend(({pos(p, 0, 0): 1, pos(q, 0, 0): 1},
                 {pos(p, 0, 0): 1, anchor: -1}))
    cols.extend({i: 1} for i, x in enumerate(w) if not x)
    return w, cols


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def check_block(k, roles, shift, extra):
    w, cols = block(k, roles, shift, extra)
    m, L = len(w)//4, 1 << k
    assert len(cols) == len(w)-1 and sum(w) == 1
    assert 4*L*L <= dot(w, w) <= 9*L*L
    pivots = {}
    for col in cols:
        assert len({i//m for i in col}) <= 2
        assert not sum(w[i]*v for i, v in col.items())
        assert len(col) in (1, 2, 4)
        if len(col) == 4:
            a, b, c, d = col
            assert a ^ b ^ c ^ d == 0
        row = dict(col)
        while row:
            i = min(row)
            if i not in pivots:
                pivots[i] = row
                break
            scale = F(row[i], pivots[i][i])
            for j, v in pivots[i].items():
                row[j] = row.get(j, 0) - scale*v
                if not row[j]:
                    del row[j]
        assert row


def cost(columns):
    gram = [[dot(x, y) for y in columns] + [sum(x)] for x in columns]
    weights = linear(gram)
    return len(columns[0])-sum(a*sum(x) for a, x in zip(weights, columns))


def refits():
    # Use two blocks. The gain computed by independent least squares must
    # match the normal-vector formula even for a dependent addition.
    blocks = [block(1, (0, 1, 2), 2, 0), block(1, (1, 2, 0), 4, 1)]
    width = len(blocks[0][0])
    cols = []
    for j, (_, rows) in enumerate(blocks):
        for row in rows:
            cols.append([row.get(i-j*width, 0) for i in range(2*width)])
    u = sum(F(1, dot(w, w)) for w, _ in blocks)
    assert cost(cols) == u
    for phi in (cols[0], [int(i % width < width//2) for i in range(2*width)],
                [int(i == 2) for i in range(2*width)]):
        b = v = 0
        for j, (w, _) in enumerate(blocks):
            d = dot(w, phi[j*width:(j+1)*width])
            b += F(d, dot(w, w))
            v += F(d*d, dot(w, w))
        assert u-cost(cols+[phi]) == (b*b/v if v else 0)


def check_randomization():
    rng = Random(721)
    for k in (1, 2, 4):
        m = 1 << (4*(k+1)-1).bit_length()
        normals = [block(k, roles, a, f)[0] for roles in permutations(range(3))
                   for a in range(m) for f in range(2)]
        for _ in range(40):
            i, j = rng.sample(range(4), 2)
            phi = [rng.randrange(-1, 2) if x//m in (i, j) else 0
                   for x in range(4*m)]
            assert any(phi[:3*m])
            dots = [dot(w, phi) for w in normals]
            assert sum(2*abs(d) >= 1 << k for d in dots) >= 1
            avg = sum(F(d, dot(w, w)) for w, d in zip(normals, dots))/len(dots)
            assert abs(avg) <= F(1, 4*(1 << (2*k)))


def greedy():
    # On three bits each pair of categories is a plane. Every nonempty
    # affine subflat in it has 1, 2 or 4 points and supports all signs.
    atoms = set()
    for a, b in combinations(range(4), 2):
        plane = (2*a, 2*a+1, 2*b, 2*b+1)
        for k in (1, 2, 4):
            for flat in combinations(plane, k):
                for signs in product((-1, 1), repeat=k):
                    v = dict(zip(flat, signs))
                    atoms.add(tuple(v.get(i, 0) for i in range(8)))
    first = [v for v in atoms if cost([v]) == 4]
    assert len(first) == 12 and min(cost([v]) for v in atoms) == 4
    for v in first:
        assert min(cost([v, z]) for z in atoms) == 0
    print("Greedy first-step ties:", len(first), "all finish at step two")


if __name__ == "__main__":
    total = 0
    for k in range(1, 7):
        for roles in permutations(range(3)):
            for shift in range(1 << (4*(k+1)-1).bit_length()):
                for extra in range(2):
                    check_block(k, roles, shift, extra)
                    total += 1
    print("Block ranks, flats and normals:", total)
    refits()
    check_randomization()
    print("Direct refits and 120 randomization checks passed")
    greedy()
