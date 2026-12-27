"""Check paired interventions against the unchanged 146 sampler and predictor."""

import unittest
from unittest.mock import patch

import numpy as np

from binary import paired148, strokes146 as strokes


class PairedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(148)
        cls.train = (rng.random((8, 28, 28)) < .18).astype(np.uint8)
        cls.pool = np.stack((cls.train[3], rng.random((28, 28)) < .22)).astype(np.uint8)
        cls.uniforms = rng.integers(strokes.SCALE, size=(5, 28, 28), dtype=np.int64)
        cls.uniforms[0] = 0
        cls.uniforms[1] = strokes.SCALE-1
        cls.donor = np.full((2, strokes.CODES), 10, dtype=np.int64)
        cls.base = strokes.draw(cls.train, cls.donor, cls.uniforms)[0]
        for a in (cls.train, cls.pool, cls.uniforms, cls.base):
            a.setflags(write=False)
        cls.free, cls.forced = paired148.generate(cls.train, cls.pool, cls.base, cls.uniforms)

    def test_shape_noop_and_first_deviation(self):
        for out in (self.free, self.forced):
            self.assertEqual(out.shape, (8, 2, 5, 28, 28))
            self.assertEqual(out.dtype, np.uint8)
            np.testing.assert_array_equal(out[3, 0], self.base)
            self.assertTrue(np.all(out[:, :, 0] == 1))
            self.assertTrue(np.all(out[:, :, 1] == 0))
        self.assertTrue(np.any(self.free != self.forced))
        for index in np.ndindex(self.free.shape[:3]):
            first = [np.flatnonzero(a[index] != self.base[index[-1]])[:1]
                     for a in (self.free, self.forced)]
            np.testing.assert_array_equal(*first)

    def test_free_uses_own_history_and_forced_uses_original_history(self):
        query = strokes.contexts(self.base).reshape(len(self.base), -1)
        for slot, j in ((0, 1), (4, 0), (7, 1)):
            changed = self.train.copy()
            changed[slot] = self.pool[j]
            actual = strokes.draw(changed, self.donor, self.uniforms)[0]
            np.testing.assert_array_equal(actual, self.free[slot, j])
            table = strokes.contexts(changed).reshape(8, -1)
            name, p = next(strokes._predict(changed.reshape(8, -1), table, query, self.donor))
            self.assertEqual(name, "local")
            expected = self.uniforms < p.reshape(self.base.shape)
            np.testing.assert_array_equal(expected, self.forced[slot, j])

    def test_replay_and_first_change_fail_closed(self):
        wrong = self.base.copy()
        wrong[2, 27, 27] ^= 1
        with self.assertRaisesRegex(ValueError, "original replay mismatch"):
            paired148.generate(self.train, self.pool, wrong, self.uniforms)
        good = (self.base, self.base)
        for steps, message in (([good, (self.base, wrong)], "reversed replay"),
                               ([good, good, (wrong, self.base)], "first changed dot")):
            with patch.object(paired148, "_pair", side_effect=steps):
                with self.assertRaisesRegex(ValueError, message):
                    paired148.generate(self.train, self.pool, self.base, self.uniforms)

    def test_invalid_inputs(self):
        u = self.uniforms
        for x, pool, grids in ((self.train[:7], self.pool, u), (self.train, self.pool[:0], u),
                               (self.train, self.pool*2, u), (self.train, self.pool, u[:-1]),
                               (self.train, self.pool, u.astype(np.int32)),
                               (self.train, self.pool, u+1), (self.train, self.pool, u-1)):
            with self.assertRaises(ValueError):
                paired148.generate(x, pool, self.base, grids)


class PositionTest(unittest.TestCase):
    def test_scalar_oracle_and_invariance(self):
        rng = np.random.default_rng(1481)
        train = rng.integers(2, size=(8, 28, 28), dtype=np.uint8)
        pool = np.stack([train[5], 1-train[0]])
        u = rng.integers(1_000_000, size=(3, 28, 28), dtype=np.int64)
        original, redraws = paired148.position(train, pool, u)
        self.assertEqual(original.shape, (3, 28, 28))
        self.assertEqual(redraws.shape, (8, 2, 3, 28, 28))
        self.assertEqual(original.dtype, np.uint8)
        self.assertEqual(redraws.dtype, np.uint8)

        def oracle(rows):
            out = np.empty(u.shape, np.uint8)
            for y, x in np.ndindex(28, 28):
                k = sum(int(row[y, x]) for row in rows)
                chance = (k*1_000_000 + 200_000 + 4)//9
                out[:, y, x] = u[:, y, x] < min(998_000, max(2_000, chance))
            return out

        np.testing.assert_array_equal(original, oracle(train))
        np.testing.assert_array_equal(redraws[5, 0], original)
        for slot, j in np.ndindex(8, 2):
            rows = train.copy()
            rows[slot] = pool[j]
            np.testing.assert_array_equal(redraws[slot, j], oracle(rows))
            agree = pool[j] == train[slot]
            np.testing.assert_array_equal(redraws[slot, j][:, agree], original[:, agree])
        order = rng.permutation(8)
        base, shuffled = paired148.position(train[order].astype(bool), pool, u)
        np.testing.assert_array_equal(base, original)
        np.testing.assert_array_equal(shuffled, redraws[order])

    def test_exact_thresholds_and_invalid_inputs(self):
        train = np.zeros((8, 28, 28), np.uint8)
        u = np.zeros((2, 28, 28), np.int64)
        for k in range(9):
            train[:k, 0, k] = 1
            threshold = (1_000_000*k + 200_004)//9
            u[:, 0, k] = threshold-1, threshold
        original, _ = paired148.position(train, train[:1], u)
        self.assertTrue(np.all(original[0, 0, :9] == 1))
        self.assertTrue(np.all(original[1, 0, :9] == 0))
        for grids in (u[:0], u[:, :27], u.astype(np.int32), u-1, u+1_000_000):
            with self.assertRaises(ValueError):
                paired148.position(train, train[:1], grids)
        for x, pool in ((train[:7], train), (train, train[:0]), (train, train*2)):
            with self.assertRaises(ValueError):
                paired148.position(x, pool, u)


if __name__ == "__main__":
    unittest.main()
