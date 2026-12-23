"""072. Local dynamics, free predictions and whole-board scoring."""
from base64 import b64decode
import json
import unittest
from unittest.mock import patch

import numpy as np

import shared_sand as s


SEED = 15_144_700


def reference(board, drift):
    # Independent grain-by-grain proposals read one frozen image.
    new = board.copy()
    for y, x in zip(*np.where(board == s.GRAIN)):
        if board[y + 1, x] == s.EMPTY:
            dest = x
        elif board[y + 1, x + drift] == s.EMPTY and board[y, x + drift] == s.EMPTY:
            dest = x + drift
        else:
            continue
        if new[y + 1, dest] != s.EMPTY:
            raise AssertionError('Two grains claimed one destination')
        new[y, x] = s.EMPTY
        new[y + 1, dest] = s.GRAIN
    return new


class Sand(unittest.TestCase):
    def test_simultaneous_drops_slides_and_conservation(self):
        initial = s.scenes(SEED, 1, 12, 16)
        right = s.advance(initial, 1)
        left = s.advance(initial, -1)
        self.assertFalse(np.array_equal(right, left))
        np.testing.assert_array_equal(right, s.advance(initial[:, :, ::-1], -1)[:, :, ::-1])
        for drift in (1, -1):
            frame = initial
            for _ in range(8):
                before = frame.copy()
                updated = s.advance(frame, drift)
                np.testing.assert_array_equal(frame, before)
                np.testing.assert_array_equal(updated, [reference(a, drift) for a in before])
                np.testing.assert_array_equal(updated == s.WALL, initial == s.WALL)
                np.testing.assert_array_equal((updated == s.GRAIN).sum((1, 2)),
                                              (initial == s.GRAIN).sum((1, 2)))
                frame = updated

    def test_raw_visible_neighborhood_and_local_determinism(self):
        frames = s.scenes(SEED, 2, 80, 16)
        x = s.patches(frames)
        np.testing.assert_array_equal(x[:, 4], frames.ravel())
        np.testing.assert_array_equal(x[17], frames[0, :3, :3].ravel())
        for drift in (1, -1):
            keys = np.ravel_multi_index(x.T, (3,) * 9)
            targets = s.advance(frames, drift).ravel()
            answers = np.empty(3**9, np.uint8)
            answers[keys] = targets
            np.testing.assert_array_equal(answers[keys], targets)

    def test_no_wall_or_mass_correction_and_no_measurements(self):
        seen = []

        class Empty:
            def scores(self, x):
                seen.append(x)
                return np.zeros((len(x), 3), np.int64)

        start = s.scenes(SEED, 3, 5, 16)
        with patch.object(s, 'advance', side_effect=AssertionError('Reference access')):
            path = s.forecast(Empty(), start, 4)
        self.assertFalse(path.flags.writeable)
        self.assertTrue((path == s.EMPTY).all())
        np.testing.assert_array_equal(seen[0][:, 4], start.ravel())
        self.assertTrue(all((x == 0).all() for x in seen[1:]))

    def test_change_score_penalizes_extra_and_wrong_changes(self):
        start = np.array([[[2, 0, 1, 0]]], dtype=np.uint8)
        truth = np.array([[[[2, 1, 0, 0]]]], dtype=np.uint8)
        predicted = np.array([[[[2, 1, 2, 1]]]], dtype=np.uint8)
        m = s.metrics(start, predicted, truth)
        self.assertEqual(m['change_iou'], 1 / 3)
        self.assertEqual(m['changed_accuracy'], 0.5)
        self.assertEqual(m['pixel_accuracy'], 0.5)
        self.assertEqual(s.metrics(start, truth, truth)['change_iou'], 1)
        self.assertEqual(s.metrics(start, start[None], truth)['change_iou'], 0)

    def test_matched_inputs_freeze_then_simulate_and_pack(self):
        n, size, count, side, steps = s.SIZES['smoke']
        events, labels = [], {}
        advance = s.advance
        train = s.scenes(SEED, 72001, n, size)
        test = s.scenes(SEED, 72002, count, side)

        class Copy:
            @staticmethod
            def scores(x):
                self.assertEqual(x.shape, (count * side**2, 9))
                events.append('predict')
                return np.eye(3, dtype=np.int64)[x[:, 4]]

        def fit(name, x, y, groups, alphabet, classes):
            self.assertEqual((alphabet, classes), (3, 3))
            self.assertEqual(groups, s.SINGLES if name == 'single' else s.GROUPS)
            np.testing.assert_array_equal(x, s.patches(train))
            labels[name] = y
            return Copy()

        def observe(frame, drift):
            events.append('train' if len(frame) == n else 'test')
            return advance(frame, drift)

        with patch.object(s, 'advance', side_effect=observe):
            result = s.run('smoke', SEED, fit)
        self.assertEqual(events, ['train'] * 2 + ['predict'] * (steps * 4) + ['test'] * (steps * 2))
        np.testing.assert_array_equal(labels['joint'], advance(train, 1).ravel())
        np.testing.assert_array_equal(labels['mirror'], advance(train, -1).ravel())
        np.testing.assert_array_equal(labels['single'], labels['joint'])
        np.testing.assert_array_equal(np.sort(labels['joint']), np.sort(labels['shuffled']))
        self.assertFalse(np.array_equal(labels['joint'], labels['shuffled']))
        self.assertIsNone(result['decision'])
        decision = s.compare(result['methods'], True)['decision']
        self.assertFalse(decision['motion'] or decision['law_specific'] or decision['passed'])
        self.assertEqual(len(set(result['prediction_digests'].values())), 1)
        self.assertLess(len(json.dumps(result, allow_nan=False)), 50 * 1024)
        raw = np.frombuffer(b64decode(result['sample']['right'][0]), np.uint8)
        pixels = ((raw[:, None] >> np.arange(0, 8, 2)) & 3).reshape(side, side)
        np.testing.assert_array_equal(pixels, advance(test, 1)[0])


if __name__ == '__main__':
    unittest.main()
