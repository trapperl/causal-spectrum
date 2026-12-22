"""Run python recursive_shortening_checks.py from this directory."""
from fractions import Fraction as F
from itertools import combinations
from math import comb, sqrt
from random import Random

from collective_influence import plan, rotation_means
from influence_space_checks import transfer
from recursive_shortening import direct_plan, flatten, gap_squared, refit, residual_squared


def check_merge():
    # A direct enumeration without pooling. Local error <= 4 by |s| <= 1.
    def rule(n):
        return (F(0),)*(n-2) + (F(-1), F(2)), F(4), F(3)

    def expand(indices, factor):
        n = len(indices)
        if n <= 3:
            leaves[indices] = leaves.get(indices, F(0)) + factor
            return
        for j, w in enumerate(rule(n)[0]):
            if w:
                for sub in combinations(indices, j):
                    expand(sub, factor*w/comb(n, j))

    leaves = {}
    expand(tuple(range(7)), F(1))
    weights, _, _ = flatten(7, 3, rule)
    for j, w in enumerate(weights):
        for sub in combinations(range(7), j):
            assert leaves.get(sub, 0) == w/comb(7, j)
    print("Nested subset enumeration matched every terminal coefficient")

    print("m  stop  longest  replacements  error budget  final one-norm")
    for m in (64, 128, 256):
        initial, radius, _ = plan(m)
        first = len(initial)-1
        means = rotation_means(m, m, 1, m)
        for stop in (first, len(plan(first)[0])-1, 0):
            weights, err, charges = flatten(m, stop)
            if stop == first:
                assert weights == initial and err == radius
            approx = sum(w*b for w, b in zip(weights, means))
            assert abs(means[-1]-approx) <= err
            print(m, stop, len(weights)-1, len(charges), round(float(err), 6),
                  round(float(sum(map(abs, weights))), 6))
    for m, limit in ((256, 256), (512, 384), (1024, 512)):
        weights, err, _ = direct_plan(m, limit)
        assert len(weights)-1 <= limit and err + F(1,16) < F(1,3)
        print("Direct", m, "limit", limit, "used", len(weights)-1,
              "radius", round(float(err), 6))


def check_refit():
    m = 256
    w, _, _ = flatten(m, 62)
    print("Merged weights, single residual radius", round(sqrt(residual_squared(m, w)), 8))
    js = [0, 2, 7, 15, 26, 36, 46, 55, 60, 62]
    weights, sq = refit(m, js)
    assert sq < F(260, 1000)**2 and F(260, 1000)+F(1,16) < F(1,3)
    assert sum(map(abs, weights)) < 47017
    for a, b in ((1, m), (1, 2*m), (1, 1)):
        means = rotation_means(m, m, a, b)
        assert (means[-1]-sum(weights[j]*means[j] for j in js))**2 <= sq
    print("Refit lengths", js)
    print("Numerators over 2^24", [int(weights[j]*(1<<24)) for j in js])
    print("Refit radius", round(sqrt(sq), 10),
          "one-norm", round(float(sum(map(abs, weights))), 6))
    assert refit(4, [4]) == ((0, 0, 0, 0, 1), 0)


def axes(K, count):
    # Coordinates (x,y) represent x|inactive> + sqrt(h) y|active>.
    # Each update rotates by theta and scales by cos(theta).
    h = K*K-1
    x, y = F(1), F(0)
    out = []
    for _ in range(count):
        x, y = (x-y)*h/(h+1), (x+h*y)/(h+1)
        out.append((x, y, h))
    return out


def word_signs(d, tests, word):
    # Exact independent simulation on the invariant two-dimensional plane
    # of each register, for both versions of the central block.
    def run(turn):
        vec = [F(1)] + [F(0)]*((1 << (d+1))-1)
        for pos in word:
            i, (x, y, h) = tests[pos]
            if i == d and not turn:
                continue
            mask = 1 << i
            for a in range(len(vec)):
                if a & mask or (i and not a & (mask >> 1)):
                    continue
                b = a | mask
                scale = (x*vec[a]+h*y*vec[b])/(x*x+h*y*y)
                vec[a], vec[b] = x*scale, y*scale
        return vec[0]
    return run(False), run(True)


def check_pair():
    rng = Random(291)
    for d in range(1, 5):
        K, j, m = transfer(d)
        link = axes(K, j) + [(F(0), F(1), K*K-1)]
        forward = [(i, a) for i in range(d) for a in link]
        tests = forward + [(d, a) for a in axes(4, 12)] + forward[::-1]
        assert len(tests) == m <= 78*d*d
        x, y, h = link[-2]
        R = h*y*y
        T = F(-92753859375, 137438953472)
        s0, s1 = word_signs(d, tests, range(m))
        assert s0 == R**d >= F(5,8) and s1 == T*s0 < -F(1,3)
        assert (s0-s1)**2 <= gap_squared(d, m)

        # A signal already exists at 2d+1. Check the exact zero boundary,
        # random repetitions and permutations, and dense ordered deletions.
        route = list(range(0, len(forward), len(link)))
        witness = route+[len(forward)]+route[::-1]
        a, b = word_signs(d, tests, witness)
        assert 0 < (a-b)**2 <= gap_squared(d, 2*d+1)
        words = [witness[:i]+witness[i+1:] for i in range(len(witness))]
        for _ in range(40):
            words.append(rng.choices(range(m), k=rng.randrange(4*d+5)))
            words.append(sorted(rng.sample(range(m), rng.randrange(m+1))))
        for word in words:
            a, b = word_signs(d, tests, word)
            assert (a-b)**2 <= gap_squared(d, len(word))
        print("Pair", d, "m", m, "full signs", round(float(s0), 6),
              round(float(s1), 6), "additional words", len(words)+1)


if __name__ == "__main__":
    check_merge()
    check_refit()
    check_pair()
