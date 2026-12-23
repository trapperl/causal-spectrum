"""Check 075 byte boundaries, changing commands, paired scores and forecast isolation."""
from unittest.mock import patch
import unittest

import numpy as np

import lag_sand as task


SEED = 15160375


class LagSand(unittest.TestCase):
    def test_raster_wrap_stays_inside_frame(self):
        for side in (16, 64):
            frame = np.random.default_rng(SEED).integers(256, size=(2, side, side), dtype='u1')
            commands = np.array([0, 1], np.uint8)
            features = task.candidates(frame, commands).reshape(2, -1, 257)
            for col in (0, 1, 127, 128, 129, 255):
                expected = np.roll(frame.reshape(2, -1), 128-col, axis=1)
                np.testing.assert_array_equal(features[:, :, col], expected)
            np.testing.assert_array_equal(features[:, :, -1],
                                          np.repeat(commands[:, None], side*side, axis=1))
            h = task.hand(side)
            self.assertEqual(set(h), {256} | {128+j*side+i for i in (-1, 0, 1)
                                              for j in (-1, 0, 1)})

    def test_alternating_pair_design(self):
        a = task.plans(SEED, 8, 32)
        self.assertEqual(a.shape, (32, 16))
        np.testing.assert_array_equal(a[::2], 1-a[1::2])
        np.testing.assert_array_equal(a[:, ::2], 1-a[:, 1::2])
        self.assertTrue((a.sum(0) == 16).all())

    def test_free_feedback_and_batch_edges(self):
        start = np.zeros((2, 16, 16), dtype=np.uint8)
        actions = task.plans(SEED, 1, 4)

        class Flip:
            def predict(self, x):
                # Overwrite all cells, including the outer rim.
                return 1-x[:, 128]

        with patch.object(task, 'CHUNK', 53), patch.object(task.sand, 'advance',
                                                          side_effect=AssertionError('Leak')):
            out = task.forecast(Flip(), start, actions)
        self.assertFalse(out.flags.writeable)
        self.assertTrue((out[::2] == 1).all() and (out[1::2] == 0).all())
        self.assertTrue((start == 0).all())

    def test_paired_discovery_and_lock_before_evaluation(self):
        events = []
        trained = {}
        original = task.sand.advance

        def advance(x, direction):
            events.append('physics')
            return original(x, direction)

        def select(x, y, count, seed):
            events.append('search')
            self.assertEqual(x.shape, (8192, 257))
            self.assertEqual(y.shape, (8192,))
            self.assertEqual(count, 10)
            np.testing.assert_array_equal(x[::2, :-1], x[1::2, :-1])
            self.assertTrue((x[::2, -1] == 0).all() and (x[1::2, -1] == 1).all())
            self.assertTrue((y[::2] != y[1::2]).any())
            return task.hand(64)

        class Copy:
            def predict(self, x):
                events.append('predict')
                return x[:, 128]

        def fit(name, x, y, groups, alphabet):
            events.append('fit')
            self.assertEqual(x.shape, (8*2*4096, 257))
            self.assertEqual(alphabet, 3)
            trained[name] = groups
            return Copy()

        with patch.object(task.sand, 'advance', side_effect=advance):
            result = task.run('smoke', SEED, fit, select)
        self.assertEqual(events, ['physics', 'physics', 'search'] +
                         (['fit'] + ['predict']*8)*4 + ['physics']*16)
        self.assertNotIn(256, trained['blind'][-1])
        self.assertEqual(trained['learned'][-1].index(256), trained['random'][-1].index(256))
        self.assertEqual(len(set(result['prediction_sha256'].values())), 1)
        self.assertIsNone(result['decision'])
        self.assertFalse(task.compare(result['methods'], result['offsets'], True)['decision']['passed'])

    def test_derivation_from_two_plans(self):
        # One grain and two possible new positions on each board.
        start = np.tile(np.array([[[1, 0, 0]]], dtype=np.uint8), (4, 1, 1))
        truth = np.array([[[[0, 1, 0]], [[0, 0, 1]]]*2], dtype=np.uint8)
        score = task.measures(truth, truth, start)
        self.assertEqual(score['change_iou'], 1)
        self.assertEqual(score['divergent_accuracy'], 1)
        self.assertEqual(score['by_board']['both_correct'], [2, 2])
        self.assertEqual(score['exact_pairs'], 2)
        error = truth.copy()
        error[:, 1::2] = error[:, ::2]
        score = task.measures(error, truth, start)
        self.assertEqual(score['change_iou'], 3/5)
        self.assertEqual(score['divergent_accuracy'], 0.5)
        self.assertEqual(score['exact_paths'], 2)
        self.assertEqual(score['exact_pairs'], 0)
        self.assertEqual(score['by_board']['both_correct'], [0, 0])


if __name__ == '__main__':
    unittest.main()
