"""Checks for recovering, composing, selecting and scoring unlabeled maps."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import motion_train as train
from .motion_learn import Operators, extend, fit, select
from .motion_world import move


class MotionLearningTests(unittest.TestCase):
    def test_replicated_batches_and_shuffled_control(self):
        rng = np.random.default_rng(185)
        eye = np.eye(8)
        turn = np.roll(eye, 2, axis=1)
        # The inverse has just one example batch. It can only enter by composition.
        x = rng.normal(size=(6, 96, 8))
        y = x @ np.stack([turn, eye, turn, turn, eye, turn.T])
        model = fit(x, y)
        self.assertEqual(sorted(model.repeats.tolist()), [2, 3])
        self.assertEqual(len(model.operators), 4)
        self.assertFalse(model.capped)
        shuffled = fit(x, np.stack([rng.permutation(batch) for batch in y]))
        self.assertEqual(len(shuffled.primitive), 0)
        np.testing.assert_array_equal(shuffled.operators, eye[None])

    def test_whitening_and_row_predictions_in_new_coordinates(self):
        rng = np.random.default_rng(102)
        q = np.roll(np.eye(4), 1, axis=1)
        # Each batch spans the same four latent coordinates in a nonorthogonal lift.
        lift = rng.normal(size=(4, 7))
        x = np.stack([rng.permutation(np.eye(4)) for _ in range(3)])
        model = fit(x @ lift, x @ q @ lift)
        basis = lift @ model.projection
        self.assertEqual(basis.shape, (4, 4))
        np.testing.assert_allclose(basis.T @ basis / 4, np.eye(4), atol=1.e-10)
        np.testing.assert_allclose(basis @ model.primitive[0], q @ basis, atol=1.e-10)
        # Pick the operation on demonstrations and apply it to independent rows.
        actions = np.stack([q, q.T, q @ q, np.eye(4)])
        demo, current = rng.normal(size=(2, 4, 4))
        def apply(rows, ops):
            return (rows[:, None] @ ops)[:, 0]
        chosen = select(demo @ basis, apply(demo, actions) @ basis, model.operators)
        np.testing.assert_allclose(apply(current @ basis, model.operators[chosen]),
                                   apply(current, actions) @ basis, atol=1.e-10)

    def test_cap_and_diagnostic_names(self):
        q = np.roll(np.eye(4), 1, axis=1)
        partial, capped = extend([q], 4, limit=3)
        self.assertTrue(capped)
        self.assertEqual(len(partial), 3)
        full, capped = extend([q], 4, limit=4)
        self.assertFalse(capped)
        # An unrelated map must not receive the closest label by default.
        np.testing.assert_array_equal(train.names([q.T, q, -q], full), [3, 1, -1])

    def test_checkpoint(self):
        x = np.stack([np.eye(3)] * 2)
        model = fit(x, np.roll(x, 1, axis=-1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'operators.npz'
            model.save(path)
            other = Operators.load(path)
        for key, value in vars(model).items():
            np.testing.assert_array_equal(getattr(other, key), value)

    def test_invalid_changes(self):
        x = np.ones((2, 8, 4))
        for a, b in [(x, x[:, :-1]), (x[0], x[0]), (x, x * np.nan), (0*x, 0*x)]:
            with self.assertRaises(ValueError):
                fit(a, b)

    def test_pixel_forecast_on_unseen_combination(self):
        # A balanced basis of zero-mean patches isolates the motion algebra.
        patches = np.zeros((64, 256))
        for i, shift in enumerate([0, 8, 128, 136]):
            patches[16*i:16*i+16, shift + train.OFFSET] = np.eye(16) - 1/16
        x = np.stack([patches] * (2 * len(train.BASIC)))
        y = np.stack([move(patches, *a) for a in train.BASIC * 2])
        model = fit(x, y)
        self.assertEqual(model.projection.shape[1], 60)
        oracle = train.oracle(None, model, 'pixels')
        labels = train.names(model.operators, oracle)
        self.assertEqual(sorted(labels.tolist()), list(range(16)))
        decode = train.decoder(x, x, model)
        code = (3, 1, 1)
        self.assertNotIn(code, train.BASIC)
        def pixels(teacher, untrained, rng, changes, split):
            self.assertEqual(split, 'test')
            return {'pixels': changes}
        with patch.object(train, 'observe', pixels), patch.object(train, 'ALL', (code,)):
            scores = train.forecast(None, None, 23, {'pixels': model}, {'pixels': decode})
        clean = scores['new_0.0']
        for name in ('pixels', 'program'):
            self.assertAlmostEqual(clean[name]['cosine_sum'] / clean[name]['n'], 1., places=6)
            self.assertLess(clean[name]['relative_sse'], 1.e-9)
        self.assertAlmostEqual(clean['copy']['cosine_sum'], 0.)
        self.assertAlmostEqual(clean['pixels_copy']['cosine_sum'], 0.)


if __name__ == '__main__':
    unittest.main()
