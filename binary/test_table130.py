"""130. Independent symmetry, counting and exact rational tests for the CPU model."""
from fractions import Fraction
from functools import lru_cache
from itertools import product
from unittest import TestCase

import numpy as np

import reference129
import table130 as model


Q = 4096
RING = (0, 1, 2, 3, 5, 6, 7, 8)


@lru_cache(maxsize=1)
def classes():
    """Canonicalize explicit 3 by 3 pictures by rotation and reflection."""
    patterns = np.array(list(product(range(3), repeat=8)))
    grid = np.zeros((len(patterns), 9), int)
    grid[:, RING] = patterns
    grid = grid.reshape(-1, 3, 3)
    codes = []
    for picture in (grid, grid[:, :, ::-1]):
        for k in range(4):
            a = np.rot90(picture, k, axes=(1, 2)).reshape(-1, 9)
            codes.append(a[:, RING] @ (3**np.arange(8)))
    representatives = np.min(codes, axis=0)
    labels = {c: i for i, c in enumerate(sorted(set(representatives)))}
    return {tuple(p): labels[c] for p, c in zip(patterns, representatives, strict=True)}


def fractional(a, b, d):
    """Enumerate three Bernoulli variables and discard incompatible triples."""
    probs = [Fraction(int(v), Q) for v in (a, b, d)]
    outcomes = []
    for bits in product((0, 1), repeat=3):
        if sum(bits) % 2:
            continue
        mass = Fraction(1)
        for x, p in zip(bits, probs, strict=True):
            mass *= p if x else 1-p
        outcomes.append((bits, mass))
    total = sum(m for _, m in outcomes)
    if not total:
        raise ValueError('Contradictory bits')
    return tuple(round(Q*sum(m for bits, m in outcomes if bits[i])/total)
                 for i in (0, 1))


class Tables(TestCase):
    def test_all_patterns_and_sign_reversals(self):
        ref = classes()
        index, reverse = model.orbits()
        self.assertEqual(len(set(ref.values())), 954)
        self.assertEqual(len(index), 6561)
        self.assertEqual(len(reverse), 954)
        for picture, expected in ref.items():
            code = sum(d*3**i for i, d in enumerate(picture))
            other = tuple((0, 2, 1)[d] for d in picture)
            self.assertEqual(index[code], expected)
            self.assertEqual(reverse[expected], ref[other])
        self.assertEqual((reverse == np.arange(954)).sum(), 26)
        self.assertFalse(reverse.flags.writeable or index.flags.writeable)

    def test_wrapped_context_and_counts(self):
        rng = np.random.default_rng(130529)
        known = rng.integers(2, size=(2, 24, 24, 2)).astype(bool)
        truth = rng.integers(2, size=known.shape).astype(bool)
        positive = truth & known
        ref = classes()
        counts = np.zeros((3, 954, 2), np.int64)
        observed, signs = model.fields(known, positive)
        contexts = model.context(observed, signs)
        for field in range(3):
            if field == 2:
                k = known.all(-1)
                t = truth[..., 0] != truth[..., 1]
            else:
                k = known[..., field]
                t = truth[..., field]
            np.testing.assert_array_equal(observed[..., field], k)
            np.testing.assert_array_equal(signs[..., field], k & t)
            for i, r, c in np.ndindex(k.shape):
                picture = []
                for dr, dc in product((-1, 0, 1), repeat=2):
                    if dr or dc:
                        site = (i, (r+dr) % 24, (c+dc) % 24)
                        picture.append(1+int(t[site]) if k[site] else 0)
                key = ref[tuple(picture)]
                self.assertEqual(contexts[i, r, c, field], key)
                if not k[i, r, c]:
                    counts[field, key, int(t[i, r, c])] += 1
        np.testing.assert_array_equal(model.count(known, positive, truth), counts)
        with self.assertRaises(ValueError):
            model.count(known, positive, ~truth)
        with self.assertRaises(ValueError):
            model.fields(known, ~known)

    def test_pooled_frequency_table_and_sign_symmetry(self):
        rng = np.random.default_rng(130530)
        counts = rng.integers(0, 10000, size=(3, 954, 2), dtype=np.int64)
        rev = model.orbits()[1]
        j = int(np.flatnonzero(rev != np.arange(954))[0])
        counts[:, j] = (0, 2**31)
        counts[:, rev[j]] = (2**31, 0)
        result = model.fit(counts)
        self.assertEqual(result.dtype, np.dtype('<u2'))
        self.assertEqual(result.nbytes, 5724)
        for field, key in np.ndindex(result.shape):
            pool = counts[field, key]+counts[field, rev[key], ::-1]
            p = Fraction(1+int(pool[1]), 2+int(pool.sum()))
            self.assertEqual(result[field, key], max(1, min(Q-1, round(Q*p))))
        np.testing.assert_array_equal(result[:, rev], Q-result)
        np.testing.assert_array_equal(result[:, j], Q-1)
        np.testing.assert_array_equal(model.fit(np.zeros_like(counts)), Q//2)
        for bad in (-1, 2**31+1):
            counts[0, 0, 0] = bad
            with self.assertRaises(ValueError):
                model.fit(counts)

    def test_rounding_and_utility_over_entire_grid(self):
        num, den = np.meshgrid(np.arange(250), np.arange(1, 31))
        exact = [round(Fraction(int(a), int(b))) for a, b in zip(num.flat, den.flat, strict=True)]
        np.testing.assert_array_equal(model.rounded(num, den).ravel(), exact)
        expected = [p*(Q-p)//1024 for p in range(Q+1)]
        for dtype in (np.int64, np.uint16):
            np.testing.assert_array_equal(model.utility(np.arange(Q+1, dtype=dtype)), expected)

    def test_product_scores_against_fraction_arithmetic(self):
        values = (0, 1, 2, 19, 327, Q//2, Q-57, Q-2, Q-1, Q)
        cases, expected = [], []
        for triple in product(values, repeat=3):
            try:
                result = fractional(*triple)
            except ValueError:
                with self.assertRaises(ValueError):
                    model.couple(np.array(triple))
            else:
                cases.append(triple)
                expected.append(result)
        self.assertEqual(len(cases), 996)
        np.testing.assert_array_equal(model.couple(np.asarray(cases, np.uint16)), expected)

    def test_unanimity_boundaries_and_clamps(self):
        # Each row of this batch tests a separate witness count or polarity.
        scenarios = [(0, 0), (15, 0), (16, 0), (16, 1),
                     (0, 15), (0, 16), (1, 16), (11, 12)]
        k = np.zeros((len(scenarios), 24, 24, 2), bool)
        x = np.zeros_like(k)
        for i, (equal, opposite) in enumerate(scenarios):
            k[i, 0, :equal+opposite] = True
            x[i, 0, equal:equal+opposite, 1] = True
        k[:, 1, 0, 0] = x[:, 1, 0, 0] = True
        k[:, 1, 1, 1] = True
        for a, b, d in ((1123, 3355, 756), (1, 1, 1), (Q-1, Q-1, 1)):
            table = np.repeat(np.array([[a], [b], [d]], '<u2'), 954, axis=1)
            coupled, direct = model.infer(k, x, table)
            for output in (coupled, direct):
                np.testing.assert_array_equal(output[k], Q*x[k].astype(int))
                self.assertTrue(((output[~k] >= 1) & (output[~k] <= Q-1)).all())
            for i, (equal, opposite) in enumerate(scenarios):
                belief = 1 if equal >= 16 and not opposite else d
                if opposite >= 16 and not equal:
                    belief = Q-1
                for r, c in ((2, 0), (1, 0), (1, 1)):
                    seen = k[i, r, c]
                    raw = np.where(seen, Q*x[i, r, c].astype(int), [a, b])
                    reference = fractional(*raw, belief)
                    expected = np.where(seen, raw, np.clip(reference, 1, Q-1))
                    np.testing.assert_array_equal(coupled[i, r, c], expected)
                    np.testing.assert_array_equal(direct[i, r, c], raw)

    def test_nearest_vote_and_inference_under_relabeling(self):
        rng = np.random.default_rng(130531)
        k = rng.integers(2, size=(2, 3, 24, 24, 2)).astype(bool)
        x = k & rng.integers(2, size=k.shape).astype(bool)
        ref = reference129.neighbors(k, x)
        np.testing.assert_array_equal(model.neighbors(k, x), np.rint(Q*ref))
        table = model.fit(rng.integers(1000, size=(3, 954, 2), dtype=np.int64))
        original = model.infer(k, x, table)
        for change in ([True, False], [False, True], [True, True]):
            altered = model.infer(k, x ^ (k & change), table)
            for before, after in zip(original, altered, strict=True):
                np.testing.assert_array_equal(after, np.where(change, Q-before, before))
