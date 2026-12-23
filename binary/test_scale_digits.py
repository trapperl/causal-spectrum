"""076. Translation, pairing, test-label isolation and summary integrity."""
import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

import lag_core
import scale_digits as digits


class DigitScale(unittest.TestCase):
    def test_shifts_preserve_addresses_without_wrap(self):
        x = np.arange(2*784).reshape(2, 784)
        src = x.reshape(-1, 28, 28)
        padded = np.pad(src, ((0, 0), (1, 1), (1, 1)))
        for dy, dx in digits.VIEWS.values():
            ref = padded[:, 1-dy:29-dy, 1-dx:29-dx]
            np.testing.assert_array_equal(digits._shift(x, dy, dx), ref.reshape(-1, 784))
        np.testing.assert_array_equal(digits._shift(x, 0, 1), digits.lag_digits._shift(x))

    def test_training_has_no_diagonal_shift(self):
        x = np.zeros((3, 784), np.uint8)
        x[:, 10*28+8] = 1
        y = np.arange(3, dtype=np.uint8)
        rep, labels = digits._training('repeated', x, y)
        np.testing.assert_array_equal(rep, np.tile(x, (5, 1)))
        aug, truth = digits._training('augmented', x, y)
        np.testing.assert_array_equal(truth, np.tile(y, 5))
        np.testing.assert_array_equal(labels, truth)
        np.testing.assert_array_equal(aug.argmax(1), np.repeat([288, 289, 287, 260, 316], 3))
        self.assertEqual(set(digits.AXIAL.values()) & set(digits.DIAGONAL.values()), set())

    def test_correlation_and_decision_boundaries(self):
        # Repeating a shift's outcomes across all four views cannot increase precision.
        a = np.array([True, False, True, False])
        b = np.zeros(4, bool)
        pair = digits._paired(digits._metrics(dict.fromkeys(digits.VIEWS, a)),
                              digits._metrics(dict.fromkeys(digits.VIEWS, b)))
        self.assertEqual(pair['diagonal'], pair['clean'])
        self.assertEqual(pair['diagonal']['gain'], .5)
        self.assertAlmostEqual(pair['diagonal']['se'], np.sqrt(1/12))
        pairs = dict(diagonal=dict(gain=.04, se=.02), clean=dict(gain=0., se=0.))
        self.assertFalse(digits._decision(pairs)['passed'])
        pairs['diagonal']['gain'] += .001
        self.assertTrue(digits._decision(pairs)['passed'])
        pairs['clean']['se'] = .01
        self.assertFalse(digits._decision(pairs)['passed'])

    def test_label_access_after_all_frozen_predictions(self):
        events = []
        original = digits.idx._idx

        def decode(raw, n, images):
            if n == 40 and not images:
                events.append('test labels')
            return original(raw, n, images)

        class Fake:
            def select(self, x, y, count, seed):
                self_check.assertEqual(len(x), 80)
                events.append('select')
                return tuple(range(count))

            def fit(self, name, x, y, groups, alphabet):
                events.append(name)
                self_check.assertEqual(x.shape, (80*digits.METHODS[name], 784))
                self_check.assertEqual(len(groups), 16)
                return self

            def predict(self, x):
                events.append('predict')
                return np.zeros(len(x), dtype=np.uint8)

        self_check = self
        with patch.dict(digits.SIZES, smoke=(80, 40)), patch.object(digits.idx, '_idx', decode):
            r = digits.run('smoke', 45, Fake())
        expected = ['select']*16
        for name in digits.METHODS:
            expected += [name] + ['predict']*9
        self.assertEqual(events, expected+['test labels'])
        self.assertIsNone(r['decision'])

    def test_reconstruction_and_rejections(self):
        ex = lag_core.Experiment('cpu')
        with patch.dict(digits.SIZES, smoke=(140, 101)):
            r = json.loads(json.dumps(digits.run('smoke', 745, ex), sort_keys=True))
            def audit(record):
                digits.verify('smoke', 745, record, ex.records, ex.selections)
            audit(r)
            for keys, bad in [(('paired', 'baseline', 'diagonal', 'se'), 100.),
                              (('methods', 'augmented', 'accuracy', 'up'), 2.),
                              (('methods', 'repeated', 'correct_bits_le_base64', 'left'), ''),
                              (('decision',), dict(passed=True))]:
                changed = copy.deepcopy(r)
                field = changed
                for k in keys[:-1]:
                    field = field[k]
                field[keys[-1]] = bad
                with self.assertRaises(ValueError):
                    audit(changed)
            ex.selections[0]['seed'] += 1
            with self.assertRaises(ValueError):
                audit(r)


if __name__ == '__main__':
    unittest.main()
