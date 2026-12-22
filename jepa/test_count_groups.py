"""Checks for the unsupervised count estimator and held-out assignment."""
import unittest

import numpy as np

from .count_groups import MAX_COUNT, discover, spectrum


class CountGroupTests(unittest.TestCase):
    def test_shared_context_spectrum(self):
        z = np.random.default_rng(784).normal(size=(52, 3))
        count, width, values = spectrum(z)
        sq = np.sum((z[:, None, :] - z[None, :, :])**2, axis=2)
        reference_width = 1.5 * np.sqrt(np.median(np.sort(sq, axis=1)[:, 20]))
        self.assertAlmostEqual(width, reference_width)
        affinity = np.exp(-sq / (2 * width**2))
        row = np.diag(affinity.sum(axis=1)**-0.5)
        col = np.diag(affinity.sum(axis=0)**-0.5)
        b = row @ affinity @ col
        expected = np.linalg.eigvalsh(b @ b.T)[::-1][:MAX_COUNT+1]
        np.testing.assert_allclose(values, expected, atol=1e-12)
        self.assertAlmostEqual(values[0], 1.)
        self.assertEqual(count, 1 + np.argmax(expected[:-1] - expected[1:]))

    def test_constant_and_isotropic_inputs(self):
        for x in (np.full((64, 12), -3.5), np.vstack([np.eye(6), -np.eye(6)])):
            model = discover(x)
            self.assertEqual(model.count, 1)
            self.assertEqual(model.basis.shape[1], 0)
            np.testing.assert_array_equal(model.predict(x[:4]), np.zeros(4))

    def test_same_signal_rank_different_counts(self):
        rng = np.random.default_rng(4823)
        for k in (3, 4, 5, 8):
            with self.subTest(k=k):
                theta = 2 * np.pi * np.arange(k) / k + 0.37
                prototypes = np.zeros((k, 9))
                prototypes[:, :2] = np.stack([np.sin(theta), np.cos(theta)], axis=1)
                # Exact duplicates force the bandwidth floor. Randomize row order.
                x = rng.permutation(prototypes.repeat(32, axis=0))
                model = discover(x)
                self.assertEqual(model.basis.shape[1], 2)
                self.assertEqual(model.count, k)
                self.assertGreater(model.width, 0.)
                names = model.predict(prototypes)
                self.assertEqual(len(np.unique(names)), k)
                ids = rng.integers(k, size=77)
                test = prototypes[ids] + rng.normal(scale=0.025, size=(len(ids), 9))
                np.testing.assert_array_equal(model.predict(test), names[ids])
                np.testing.assert_array_equal(model.predict(test[:1]), names[ids[:1]])

    def test_wide_inputs_and_orthogonal_transform(self):
        rng = np.random.default_rng(114)
        # More features than observations exercises the dual projection.
        x = rng.normal(scale=0.02, size=(80, 96))
        x[::2, 0] += 1
        x[1::2, 0] -= 1
        q, _ = np.linalg.qr(rng.normal(size=(96, 96)))
        expected = np.arange(80) % 2
        for features in (x, x @ q + 7):
            model = discover(features)
            self.assertEqual(model.count, 2)
            self.assertEqual(model.basis.shape, (96, 1))
            np.testing.assert_allclose(model.basis.T @ model.basis, np.eye(1), atol=1e-10)
            predicted = model.predict(features)
            np.testing.assert_array_equal(predicted[:, None] == predicted,
                                          expected[:, None] == expected)

    def test_invalid_input(self):
        for x in (np.zeros(6), np.zeros((4, 2, 1)), np.zeros((2, 8)), np.zeros((6, 1)),
                  np.full((5, 4), np.nan), np.full((5, 4), np.inf)):
            with self.assertRaises(ValueError):
                discover(x)
