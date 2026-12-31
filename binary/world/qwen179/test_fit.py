"""Independent CPU comparisons for discovery, selection and cut-local reads."""
import unittest

import numpy as np

from ..qwen177.search import _energy
from ..qwen178.fold import fit as fit178
from .fit import Scores, Walk, fit


def _apply(x, w, survivors, edit):
    ids, read = edit
    updated = w.copy()
    updated[:, ids] = read
    return x[:, survivors] @ updated[:, survivors].T


class SelectionTests(unittest.TestCase):
    def test_walk_against_dense_both_signs(self):
        rng = np.random.default_rng(179)
        x = rng.integers(-3, 4, size=(9, 21)).astype(np.float32)
        x[2] = x[:, 0] = 0
        energy = rng.uniform(.1, 4, x.shape[1])
        donors, survivors = np.split(rng.permutation(len(energy)), [7])
        m = np.column_stack((x.T.clip(min=0), (-x.T).clip(min=0))).astype(float)
        dr = np.linalg.pinv(np.diag(m.sum(1)))
        dc = np.linalg.pinv(np.diag(m.sum(0)))
        # Reversing the donor sign swaps its halves, leaving global masses fixed.
        w = dr @ m @ dc @ m.T
        reversed_w = dr @ np.roll(m, len(x), axis=1) @ dc @ m.T
        source = np.sqrt(energy[donors])
        score = np.maximum(source @ w[donors], source @ reversed_w[donors])
        self.assertTrue(np.any(score[survivors] > source @ w[donors][:, survivors]))
        expected = sorted(survivors, key=lambda j: (-score[j], -energy[j], j))
        walk = Walk(x, energy)
        for count in (0, 1, 8, 64):
            np.testing.assert_array_equal(walk.choose(donors, survivors, count), expected[:count])

    def test_residual_score_is_squared_error_reduction(self):
        rng = np.random.default_rng(179)
        x = rng.integers(-3, 4, (9, 17)).astype(np.float32)
        x[:, 0] = 0
        x[:, 2] = -128*x[:, 1]
        score = Scores(x, np.ones((1, x.shape[1])))
        for width in (3, 19):
            residual = rng.normal(size=(len(x), width))
            expected = []
            for col in x.T.astype(float):
                basis = col[:, None]
                fitted = basis @ np.linalg.lstsq(basis, residual, rcond=None)[0]
                expected.append((residual**2).sum() - ((residual-fitted)**2).sum())
            actual = score(residual)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
            self.assertEqual(actual[1], actual[2])

    def test_residual_step_finds_survivor_outside_walk_shortlist(self):
        a, b = np.eye(2, dtype=np.float32)
        x = np.column_stack((a+b, 128*a, 64*a, b/128))
        w = np.ones((1, 4), np.float32)
        order, energy = np.arange(4), _energy(w, x)
        walk = Walk(x, energy)
        np.testing.assert_array_equal(walk.choose(order[:1], order[1:], 2), [1, 2])
        bank, stats = fit(x, w, energy, order, [1], count=2, ridge=0)
        np.testing.assert_array_equal(bank[1][0], [1, 3])
        np.testing.assert_array_equal(_apply(x, w, order[1:], bank[1]), x @ w.T)
        self.assertAlmostEqual(stats["1"]["pinned_residual"], np.sqrt(.5))
        self.assertEqual(stats["1"]["current_residual"], 0.)

    def test_one_slot_prefers_residual_decrease(self):
        a, b = np.eye(2, dtype=np.float32)
        x = np.column_stack((a+b, 128*a, (a+2*b)/128))
        w = np.ones((1, 3), np.float32)
        order, energy = np.arange(3), _energy(w, x)
        walk = Walk(x, energy)
        np.testing.assert_array_equal(walk.choose(order[:1], order[1:], 1), [1])
        bank, _ = fit(x, w, energy, order, [1], count=1)
        np.testing.assert_array_equal(bank[1][0], [2])


class RepairTests(unittest.TestCase):
    def test_a109_width_and_nested_cuts(self):
        # Reproduce the original desk/178-math.md example. Channel 24064
        # survives the final cut but loses to unrelated incoming walk mass.
        k = 24_064
        labels = np.r_[0, 1 + np.arange(k-1) % 63, 0, 1 + np.arange(1535) % 63]
        x = np.eye(64, dtype=np.float32)[:, labels]
        w = np.array([[1.] + [2.]*(k-1) + [3.]*1536], dtype=np.float32)
        energy = _energy(w, x)
        order = np.argsort(energy, kind="stable")
        cuts = [1, k]
        old = fit178(x, w, energy, order, cuts)
        original = x @ w.T
        first = _apply(x, w, order[1:], (old["anchors"], old["1"]))
        self.assertEqual((original[0, 0], first[0, 0]), (4., 3.))
        self.assertEqual(np.count_nonzero(first != original), 1)
        bank, stats = fit(x, w, energy, order, cuts)
        self.assertEqual(stats["1"]["pinned_residual"], 1.)
        self.assertEqual(stats["1"]["current_residual"], 0.)
        for cut in cuts:
            np.testing.assert_array_equal(_apply(x, w, order[cut:], bank[cut]), original)
            self.assertEqual(stats[str(cut)]["exact_donors"], cut)

        # Move the only partner outside the final pool and require -1/3.
        # It can repair the first cut, but cannot repair the largest cut.
        x[:, [k-1, k]] = x[:, [k, k-1]]
        x[:, k-1] *= -3
        w[0, 0] = 3
        w[0, 1:k-1] = 4
        w[0, k:] = 7
        energy = _energy(w, x)
        np.testing.assert_array_equal(order, np.argsort(energy, kind="stable"))
        bank, stats = fit(x, w, energy, order, cuts)
        np.testing.assert_array_equal(bank[1][0], [k-1])
        np.testing.assert_array_equal(bank[1][1], [[1.]])
        np.testing.assert_array_equal(_apply(x, w, order[1:], bank[1]), x @ w.T)
        self.assertGreater(stats[str(k)]["all_residual"], 0.)
        self.assertTrue(np.all(bank[k][0] >= k))

    def test_exact_and_approximate_share_a_read(self):
        a, b, c = np.eye(3, dtype=np.float32)
        x = np.column_stack((a, 2*a, a+b+c, -3*a, b, c, 128*b))
        w = np.array([[3, 6, 3, 7, 1, 2, 3], [6, 0, 6, 2, 1, 4, 2]], np.float32)
        saved = w.copy()
        order = np.arange(7)
        bank, stats = fit(x, w, _energy(w, x), order, [3, 1, 3], count=3, ridge=0)
        self.assertEqual(stats["3"]["exact_donors"], 2)
        self.assertEqual(stats["3"]["exact_partners"], 1)
        np.testing.assert_array_equal(bank[3][0], [3, 6, 5])
        np.testing.assert_array_equal(bank[3][1][:, 0], [1., -2.])
        np.testing.assert_array_equal(_apply(x, w, order[3:], bank[3]), x @ w.T)
        np.testing.assert_array_equal(w, saved)

    def test_more_exact_groups_than_approximate_budget(self):
        x = np.tile(np.eye(3, dtype=np.float32), 2)
        w = np.arange(12, dtype=np.float32).reshape(2, 6)
        order = np.arange(6)
        bank, stats = fit(x, w, _energy(w, x), order, [3], count=1, ridge=10., spans=False)
        self.assertEqual(stats["3"]["anchors"], 3)
        np.testing.assert_array_equal(_apply(x, w, order[3:], bank[3]), x @ w.T)

    def test_silent_noop_and_cancelling_read(self):
        a, b = np.eye(2, dtype=np.float32)
        x = np.column_stack((0*a, a, b, a+b, a-b))
        w = np.array([[5, 1, 1, -1, 4]], np.float32)
        order = np.arange(5)
        bank, stats = fit(x, w, _energy(w, x), order, [1, 4])
        for k in (1, 4):
            self.assertEqual(stats[str(k)]["silent_donors"], 1)
            self.assertEqual(stats[str(k)]["anchors"], 0)
            self.assertEqual(bank[k][1].shape, (1, 0))
            np.testing.assert_array_equal(_apply(x, w, order[k:], bank[k]), x @ w.T)

    def test_validation(self):
        x = np.eye(4, dtype=np.float32)
        defaults = dict(x=x, weight=x, energy=np.ones(4), order=np.arange(4), cuts=[1])
        for bad in (dict(x=x[:0]), dict(x=x.astype(float)), dict(x=x*np.nan),
                    dict(weight=x[:0]), dict(weight=x[:, :2]), dict(energy=-np.ones(4)),
                    dict(energy=np.full(4, np.inf)), dict(order=[0, 1, 1, 3]),
                    dict(order=np.arange(4.)), dict(cuts=[]), dict(cuts=[0]),
                    dict(cuts=[4]), dict(cuts=[1.5]), dict(cuts=[True]),
                    dict(ridge=-1.), dict(count=1.5),
                    dict(ridge=np.nan), dict(count=0)):
            with self.assertRaises(ValueError):
                fit(**(defaults | bad))
