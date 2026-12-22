"""Regression checks for the matched JEPA experiment. Run from the project root."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .model import JEPA, response_kernel
from .world import STATES, observed_effects, panel, split_layouts, train_batch


class WorldTests(unittest.TestCase):
    def test_layout_splits_are_disjoint(self):
        splits = split_layouts()
        self.assertEqual([len(splits[k]) for k in ('train', 'validation', 'test')],
                         [192, 64, 128])
        layouts = np.concatenate(list(splits.values()))
        np.testing.assert_array_equal(np.unique(layouts, axis=0).shape, layouts.shape)

    def test_balanced_effects_and_matched_scenery(self):
        layouts = split_layouts()['train']
        hist, future = train_batch(np.random.default_rng(17), layouts, 64)
        effects = observed_effects(hist, future)
        signatures, counts = np.unique(effects, axis=0, return_counts=True)
        np.testing.assert_array_equal(signatures, STATES)
        np.testing.assert_array_equal(counts, 4)
        with self.assertRaises(ValueError):
            train_batch(np.random.default_rng(17), layouts, 31)

        histories, candidates = panel(layouts[:2], seed=12)
        self.assertEqual(candidates.shape, (2, 2, 4, 256))
        for h, c in zip(histories.reshape(2, 16, 4, 256), candidates):
            # The last frame cannot distinguish responses. All four initial
            # pulses are visible before it, and each changes four pixels.
            np.testing.assert_array_equal(h[:, -1], np.repeat(h[:1, -1], 16, axis=0))
            np.testing.assert_array_equal(np.count_nonzero(h - h[:, -1:], axis=(1, 2)), 16)
            np.testing.assert_array_equal(observed_effects(h[[0, -1]], c), STATES[[0, -1]])
            for i, signs in enumerate(STATES):
                actual = (h[i] - h[i, -1]).sum(axis=0)
                expected = (c[(signs > 0).astype(int), np.arange(4)] - h[i, -1]).sum(0)
                np.testing.assert_array_equal(actual, expected)

    def test_kernel_geometry(self):
        effects = np.repeat(STATES, 2, axis=0)
        for arm, rank in [('exact', 15), ('spectral', 4)]:
            k = response_kernel(effects, arm)
            np.testing.assert_allclose(k, k.T, atol=1e-6)
            np.testing.assert_allclose(k.sum(axis=1), 0, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(k), 1, atol=1e-6)
            self.assertEqual(np.linalg.matrix_rank(k, tol=1e-5), rank)
        # Balanced independent switches make the spectral kernel equivalent
        # to the normalized linear Gram matrix of the observed response signs.
        raw = effects @ effects.T
        np.testing.assert_allclose(response_kernel(effects, 'spectral'),
                                   raw / np.linalg.norm(raw), atol=1e-6)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)
        self.x, self.y = train_batch(self.rng, split_layouts()['train'], 16)
        self.model = JEPA(11)

    def test_directional_gradients(self):
        model = self.model
        model.params = {k: v.astype(np.float64) for k, v in model.params.items()}
        x = self.x.astype(np.float64)
        target = model.targets(self.y).astype(np.float64)  # Fixed for both perturbations.
        kernel = response_kernel(observed_effects(self.x, self.y), 'spectral')
        strength = 0.37
        _, _, grads = model.loss_grad(x, target, kernel, strength)

        def objective():
            z, _ = model.encode(x)
            pred, _ = model.predict(z)
            centered = z - z.mean(axis=0)
            gram = centered @ centered.T
            score = (gram * kernel).sum() / np.sqrt(np.sum(gram**2) + 1e-12)
            return ((pred - target)**2).sum(-1).mean() + strength * (1 - score)

        eps = 1e-5
        for key, w in model.params.items():
            with self.subTest(parameter=key):
                direction = self.rng.standard_normal(w.shape)
                direction /= np.linalg.norm(direction)
                model.params[key] = w + eps * direction
                high = objective()
                model.params[key] = w - eps * direction
                low = objective()
                model.params[key] = w
                np.testing.assert_allclose((high - low) / (2 * eps),
                                           (grads[key] * direction).sum(), atol=1e-8, rtol=1e-5)

    def test_ema_and_checkpoint(self):
        model = self.model
        self.assertEqual(sum(w.size for w in model.params.values()), 1_009_088)
        initial = {k: v.copy() for k, v in model.teacher.items()}
        target = model.targets(self.y)
        repeated = np.repeat(self.y.reshape(-1, 1, 256), 4, axis=1)
        reference, _ = model.encode(repeated)
        np.testing.assert_allclose(target, reference.reshape(target.shape), atol=1e-6)
        _, _, grads = model.loss_grad(self.x, target)
        model.update(grads, lr=0.001, ema=0.9)
        for k, w in model.teacher.items():
            self.assertFalse(np.array_equal(initial[k], model.params[k]))
            np.testing.assert_allclose(w, 0.9 * initial[k] + 0.1 * model.params[k], atol=1e-7)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'weights.npz'
            model.save(path)
            copy = JEPA.load(path)
        np.testing.assert_array_equal(copy.targets(self.y), model.targets(self.y))
        for k, v in model.params.items():
            np.testing.assert_array_equal(copy.params[k], v)
