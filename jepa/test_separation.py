"""Checks for paired histories, contrast construction and the separation objective."""
import unittest

import numpy as np

from .curriculum import Selector, TRAIN_PATHS, batch
from .separation import context_delta, paired_batch, separation_loss


def reference_loss(pred, target, delta):
    mse = ((pred - target)**2).sum(axis=-1)
    margin = (pred * delta).sum(axis=-1)
    return (mse + 0.2 * np.logaddexp(0., -margin / 0.1)).mean()


class SeparationTests(unittest.TestCase):
    def test_paired_observations(self):
        for index in (0, 79, 80, 159, 160, 319):
            x, y, paths = paired_batch(11, index)
            self.assertEqual(x.shape, (128, 4, 256))
            self.assertEqual(y.shape, (128, 4, 256))
            self.assertEqual(paths.shape, (4, 4))
            for actual, original in zip((x[:64], y[:64], paths), batch(11, index)):
                np.testing.assert_array_equal(actual, original)
            self.assertTrue(set(map(tuple, paths)) <= set(map(tuple, TRAIN_PATHS)))
            s, a, b, k = paths.T
            rest = x[:, -1:]
            np.testing.assert_array_equal(rest[64:], rest[:64])
            pulses = (x - rest).reshape(128, 4, 2, 8, 2, 8)
            # Every pixel, including its timing, is unchanged outside the two candidates.
            flip = np.ones(4)
            flip[[a[0], b[0]]] = -1
            np.testing.assert_array_equal(pulses[64:], pulses[:64] * flip.reshape(2, 1, 2, 1))
            signs = np.sign(pulses.sum((1, 3, 5)).reshape(128, 4))
            expected = np.where(signs[:, s] > 0, signs[:, a], signs[:, b])
            display = (y - rest).reshape(128, 4, 2, 8, 2, 8).sum((3, 5)).reshape(128, 4, 4)
            np.testing.assert_array_equal(display, 4 * expected[..., None] * np.eye(4)[k])
            np.testing.assert_array_equal(y[:64] - rest[:64], rest[64:] - y[64:])

    def test_context_delta(self):
        rng = np.random.default_rng(5)
        y = rng.normal(size=(64, 4, 64)).astype(np.float32)
        effects = np.stack([rng.permutation([-1., 1.] * 32) for _ in range(4)], axis=1)
        effects = effects.astype(np.float32)
        delta = context_delta(y, effects)
        self.assertEqual(delta.shape, y.shape)
        for i in range(4):
            positive = effects[:, i] > 0
            contrast = y[positive, i].mean(0) - y[~positive, i].mean(0)
            np.testing.assert_allclose(delta[:, i], effects[:, i, None]*contrast, atol=1e-6)
        # Renaming the two groups and shifting both by a common vector leave the signal intact.
        shifted = y + rng.normal(size=(1, 4, 64)).astype(np.float32)
        np.testing.assert_allclose(context_delta(shifted, -effects), delta, atol=2e-6)

    def test_prediction_gradient(self):
        rng = np.random.default_rng(20)
        pred, target, delta = rng.normal(size=(3, 4, 7, 64)) / 8
        loss, dp = separation_loss(pred, target, delta)
        np.testing.assert_allclose(loss, reference_loss(pred, target, delta), atol=1e-9)
        direction = rng.normal(size=pred.shape)
        eps = 1e-6
        high = reference_loss(pred + eps*direction, target, delta)
        low = reference_loss(pred - eps*direction, target, delta)
        np.testing.assert_allclose((high-low)/(2*eps), (dp*direction).sum(), atol=1e-8)

    def test_selector_gradient(self):
        rng = np.random.default_rng(21)
        model = Selector(27)
        model.params = {k: a.astype(np.float64) for k, a in model.params.items()}
        paths = TRAIN_PATHS[[0, 3, 18, 26]]
        z = rng.normal(size=(8, 64)) / 8
        target = rng.normal(size=(8, 4, 64)) / 8
        delta = target - np.roll(target, 4, axis=0)

        def objective(pred, tgt):
            return separation_loss(pred, tgt, delta.swapaxes(0, 1))

        def value():
            return reference_loss(model.predict_paths(z, paths), target, delta)

        loss, grads, dz = model.head_grad(z, target, paths, objective=objective)
        np.testing.assert_allclose(loss, value(), atol=1e-9)
        for name, grad in {**grads, 'z': dz}.items():
            with self.subTest(name=name):
                param = z if name == 'z' else model.params[name]
                direction = rng.normal(size=param.shape)
                direction /= np.linalg.norm(direction)
                base, eps = param.copy(), 1e-5
                param[:] = base + eps*direction
                high = value()
                param[:] = base - eps*direction
                low = value()
                param[:] = base
                np.testing.assert_allclose((high-low)/(2*eps), (grad*direction).sum(),
                                           atol=1e-8, rtol=1e-5)

    def test_training_directions(self):
        from .separation import Directions
        stats = Directions(2)
        paths = np.array([[1, 0, 3, k] for k in range(4)])
        delta = np.array([[[2., 1.]], [[-2., 1.]]], dtype=np.float32).repeat(4, axis=1)
        signs = np.array([[1.], [-1.]], dtype=np.float32).repeat(4, axis=1)
        stats.add(delta, signs, paths)
        info = stats.fit()
        np.testing.assert_allclose(info['explained'], 0.8)
        np.testing.assert_allclose(info['absolute_cosine'], 1.)
        target = np.concatenate((delta / 2, -delta / 2))
        effects = np.concatenate((signs, -signs))
        raw = stats.direction('separation', target, effects, paths)
        np.testing.assert_array_equal(raw, 2 * target)
        expected = raw.copy()
        expected[..., 1] = 0.
        for method in ('projected', 'mean'):
            np.testing.assert_allclose(stats.direction(method, target, effects, paths), expected)
        stats.axes *= -1
        np.testing.assert_allclose(stats.direction('projected', target, effects, paths), expected)

    def test_new_layouts_and_scorer(self):
        from .curriculum import outcomes
        from .curriculum_evaluate import inputs
        from .separation_evaluate import evaluate, test_layouts
        from .world import panel
        codes = np.random.default_rng(104729).permutation(16**4)[:896]
        earlier = (codes[:, None] // (16 ** np.arange(4))) % 16
        self.assertEqual(len(np.unique(np.vstack([earlier, test_layouts()]), axis=0)), 1024)

        class Observer:
            @staticmethod
            def encode(hist):
                d = (hist - hist[:, -1:]).sum(1)
                return np.sign(d.reshape(-1, 2, 8, 2, 8).sum((2, 4)).reshape(-1, 4)), None

            @staticmethod
            def predict_paths(z, paths):
                return outcomes(z, paths)[..., None] * np.eye(4)[paths[:, 3]]

        model = Observer()
        hist = panel(test_layouts()[:2], 55)[0]
        target = np.stack([-np.eye(4), np.eye(4)])[None].repeat(2, axis=0)
        scores = evaluate(model, inputs(model, hist), target, (np.eye(4), np.zeros(4)), True)
        self.assertEqual(scores['masked_disagree'], 50.)
        self.assertEqual(scores['blind'], 50.)
        self.assertEqual(scores['disagree'], 100.)
        self.assertEqual(scores['both_correct'], 100.)
        self.assertEqual(scores['margin'], 2.)
        self.assertEqual(scores['calibrated'], 100.)

    def test_checkpoint_selection(self):
        from .separation_validation import VALID_PATHS, choose, layouts
        from .curriculum import TEST_PATHS
        self.assertEqual(choose({'160': 90., '320': 90.}), 160)
        self.assertEqual(choose({'160': 71., '320': 80.}), 320)
        self.assertEqual(choose({'160': 89., '320': 82.}), 160)
        valid, test = layouts()
        codes = np.random.default_rng(104729).permutation(16**4)[:1024]
        previous = (codes[:, None] // (16 ** np.arange(4))) % 16
        self.assertEqual(len(np.unique(np.vstack((previous, valid, test)), axis=0)), 1216)
        self.assertEqual((len(valid), len(test)), (64, 128))
        self.assertEqual(len(set(map(tuple, VALID_PATHS))), 24)
        self.assertTrue(set(map(tuple, VALID_PATHS)) <= set(map(tuple, TRAIN_PATHS)))
        self.assertFalse(set(map(tuple, VALID_PATHS)) & set(map(tuple, TEST_PATHS)))
