"""Exhaust the 113 displacement triples without reading any study or score.

Each bit represents one projection. Intersect three pair masks to find a
single projection separating the entire triple. A four-panel witness uses
half-open intervals of width 12 on the 48-cycle, so residues in a shared
bucket differ by at most 11. The gcd condition gives equally many origins
in every bucket even when the projection skips some residues.
"""
from collections import Counter
from functools import cache
from itertools import combinations, product
import json
from math import comb, gcd, prod


N = 48
WIDTH = N // 4


def pair_masks(points, projections, modulus, gap):
    """For each pair of offsets, mark projections with enough circular distance."""
    @cache
    def mask(dy, dx):
        bits = 0
        for i, (a, b) in enumerate(projections):
            distance = (a*dy + b*dx) % modulus
            if gap <= distance <= modulus-gap:
                bits |= 1 << i
        return bits

    return [[mask(y-r, x-c) for r, c in points] for y, x in points]


def audit():
    points = [p for p in product(range(-6, 7), repeat=2) if p != (0, 0)]
    three = [p for p in product(range(3), repeat=2) if p != (0, 0)]
    four = [(a, b) for a, b in product(range(N), repeat=2) if WIDTH % gcd(a, b, N) == 0]
    small = pair_masks(points, three, 3, 1)
    large = pair_masks(points, four, N, WIDTH)

    # Independently count choices of one offset from each of three distinct
    # residue classes in F_3². This should agree with the mod-3 witnesses.
    classes = Counter((y % 3, x % 3) for y, x in points)
    expected_three = sum(prod(sizes) for sizes in combinations(classes.values(), 3))
    histogram = {'3': 0, '4': 0}
    failures = 0
    example = None
    for i, j, k in combinations(range(len(points)), 3):
        if small[i][j] & small[i][k] & small[j][k]:
            histogram['3'] += 1
        elif large[i][j] & large[i][k] & large[j][k]:
            histogram['4'] += 1
        else:
            failures += 1
            if example is None:
                example = [points[i], points[j], points[k]]

    total = sum(histogram.values()) + failures
    if total != comb(len(points), 3) or total != 776216 or histogram['3'] != expected_three:
        raise ValueError('Triple enumeration or residue-class count disagrees')
    return dict(side=N, offsets=len(points), triples=total, histogram=histogram,
                distinct_mod3=expected_three, balanced_projections=len(four),
                failures=failures, first_failure=example)


if __name__ == '__main__':
    result = audit()
    print(json.dumps(result, sort_keys=True))
    if result['failures']:
        raise SystemExit(1)
