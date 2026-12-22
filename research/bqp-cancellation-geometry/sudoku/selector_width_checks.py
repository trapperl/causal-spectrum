"""Finite checks for selector_width.md, including the earlier core routine."""
from itertools import permutations, product
from random import Random

from .rank_selection import compress, parity
from .selector_width import (combine, dependence, factors, place_bits,
                             pull_outputs, route, segments, selected, split)


def basis(rows):
    pivots = {}
    for v in rows:
        while v:
            p = v.bit_length()-1
            if p not in pivots:
                pivots[p] = v
                break
            v ^= pivots[p]
    return list(pivots.values())


def gates():
    for op in ("and", "or"):
        instance = split(2, [(op, 0, 1)])
        for x in range(8):
            point = 1 | (x << 1)
            ok = all(not (parity(p, point) and parity(q, point))
                     for p, q in instance.pairs[:2])
            assert ok == (instance.evaluate(x & 3) == x)
        for x in range(1 << instance.n):
            assert any(parity(p, 1 | x << 1) and parity(q, 1 | x << 1)
                       for p, q in instance.pairs)
    print("two gate tables and both 256-word split systems checked")


def odd_flags():
    # Exhaust all flags and slot failures for one original check.
    for s in range(1, 5):
        for a, b, raw, slots in product(range(2), range(2), range(1 << (s-1)),
                                       range(1 << (2*s))):
            flags = raw | ((1 ^ (raw.bit_count() & 1)) << (s-1))
            ok = True
            for j in range(s):
                p, q = slots >> (2*j) & 1, slots >> (2*j+1) & 1
                on = flags >> j & 1
                ok &= not (p*q or on*(p ^ a) or on*(q ^ b))
            assert not ok or not (a*b)
    print("odd-flag soundness through four slots checked")


def all_orders():
    instance = split(1, [])
    routed = route(instance)
    core = compress(routed.n, factors(routed.pairs))
    count = 0
    for placement in permutations(range(4)):
        pins, images = routed.restriction(placement)
        # Check every original selector string, even outside the grid.
        for y in range(16):
            bits = pins | place_bits(y, placement)
            rows = selected(routed.pairs, bits)
            target = selected(instance.pairs, y)
            projected = [combine(images, v) for v in rows]
            assert not any(projected[4:])
            assert [projected[j] for j in placement] == list(target)
            restricted = [pair[bits >> i & 1] for i, pair in zip(core.names, core.rows)]
            w, null = dependence([(a << 1) | b for a, b in restricted])
            assert w is not None
            # Checking one solution and all kernel directions covers the
            # entire affine space of possible contradiction coefficients.
            for mask in (w,) + null:
                lifted = place_bits(mask, core.names)
                assert combine(rows, lifted) == int(mask == w)
                assert combine(target, pull_outputs(lifted, placement)) == int(mask == w)
            count += 1
    print("all 24 active slot orders, core lifts and restrictions", count)


def grid():
    rng = Random(1111)
    f = split(3, [("and", 0, 1), ("or", 0, 1),
                  ("and", 2, 4), ("or", 3, 5)])
    pos = [x for x in range(8) if x.bit_count() >= 2]
    neg = [x for x in range(8) if x not in pos]
    assert all(f.evaluate(x) >> (f.wires-1) == int(x in pos) for x in range(8))
    routed = route(f, len(f.pairs)+3)
    # Read selected rows in shuffled order to vary the chosen dependencies.
    for _ in range(8):
        placement = rng.sample(range(routed.slots), len(f.pairs))
        pins, images = routed.restriction(placement)
        tiles = [[] for _ in range(f.inputs)]
        H = []
        for a in pos:
            row, parts = 0, [0]*f.inputs
            for j, b in enumerate(neg):
                y = f.side(a, 0) | f.side(b, 1)
                bits = pins | place_bits(y, placement)
                rows = selected(routed.pairs, bits)
                assert all(combine(images, r) == 0 for r in rows[routed.slots:])
                order = rng.sample(range(len(rows)), len(rows))
                coeff, _ = dependence([rows[i] for i in order])
                assert coeff is not None
                w = place_bits(coeff, order)
                assert combine(rows, w) == 1
                row |= w << (j*len(rows))
                local = pull_outputs(w, placement)
                assert combine(selected(f.pairs, y), local) == 1
                t = f.tiles(a, b, local)
                assert t & ~(a & ~b) == 0
                for i in range(f.inputs):
                    parts[i] |= ((t >> i) & 1) << j
            H.append(row)
            assert parts[0] ^ parts[1] ^ parts[2] == (1 << len(neg))-1
            for i, part in enumerate(parts):
                tiles[i].append(part)
        programs = [basis(T) for T in tiles]
        assert max(map(len, programs)) <= len(basis(H))
        for x in range(8):
            available = [v for i, vecs in enumerate(programs) if x >> i & 1 for v in vecs]
            accepted = len(basis(available+[(1 << len(neg))-1])) == len(basis(available))
            assert accepted == (x in pos)
    print("eight routed grids, 128 row identities and 64 span-program evaluations checked")


def many_reads():
    rng = Random(129)
    for k in range(1, 7):
        s = 4*(4**k)**2 if k <= 3 else 1536
        for _ in range(4):
            schedule = list(range(s))*k
            rng.shuffle(schedule)
            masks = segments(schedule, s, k)
            assert max(masks).bit_length() <= 4*k*k
            assert all(v.bit_count() <= k for v in masks)
            # Count ordered pairs with disjoint sets of intervals.
            by_interval = [0]*(4*k*k)
            for i, v in enumerate(masks):
                for j in range(v.bit_length()):
                    if v >> j & 1:
                        by_interval[j] |= 1 << i
            for v in masks:
                hits = 0
                for j in range(v.bit_length()):
                    if v >> j & 1:
                        hits |= by_interval[j]
                assert 2*hits.bit_count() <= s
    print("24 shuffled reread schedules, interval and disjointness bounds checked")


if __name__ == "__main__":
    gates()
    odd_flags()
    all_orders()
    grid()
    many_reads()
