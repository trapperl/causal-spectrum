"""073. Verify splitting, layout, ranking, frozen decisions and error masks."""
from base64 import b64decode
import json
from unittest.mock import patch
import unittest

import numpy as np

import lag_digits as digits


class LagDigits(unittest.TestCase):
    def test_pools(self):
        # Recover pool membership without invoking either fitting implementation.
        seen = []
        x = np.arange(784)[None, :]

        def pick(pool, target, count, seed):
            self.assertEqual(pool.shape, (1, 49))
            self.assertEqual(count, 14)
            seen.append((seed, pool[0]))
            return tuple(range(0, 28, 2))

        groups = digits._groups('full', 1, x, np.array([0]), pick)
        self.assertEqual([seed for seed, _ in seen], list(range(2, 130)))
        self.assertEqual(len(groups['random']), 128)
        self.assertEqual(len(groups['learned']), 128)
        for i in range(0, 128, 16):
            pixels = np.concatenate([v for _, v in seen[i:i+16]])
            np.testing.assert_array_equal(np.sort(pixels), np.arange(784))
        for (_, pool), chosen, control in zip(seen, groups['learned'], groups['random'], strict=True):
            self.assertEqual(chosen, tuple(pool[0:28:2]))
            self.assertEqual(len(set(control)), 14)
            self.assertTrue(set(control) <= set(pool))
        self.assertEqual(groups['hand'], digits.idx._groups(16900000))
        with self.assertRaises(ValueError):
            digits._groups('pilot', 1, x, None, lambda *a: (0,)*14)

    def test_shift(self):
        x = np.arange(28*28*2).reshape(2, 784)
        out = digits._shift(x).reshape(-1, 28, 28)
        self.assertTrue((out[:, :, 0] == 0).all())
        np.testing.assert_array_equal(out[:, :, 1:], x.reshape(-1, 28, 28)[:, :, :-1])

    def test_selective_risk_and_flags(self):
        votes = np.ones((100, 256), np.int64)
        votes[:, 3] += 5
        votes[89:, 1] += 4
        votes[0, 3] += 1
        class Stub:
            def scores(self, query):
                return votes

        ranks = digits._freeze(Stub(), np.zeros((100, 784), np.uint8))
        # Stable ties sorted by test ID after raw margin.
        np.testing.assert_array_equal(ranks['order'], np.arange(100))
        truth = np.full(100, 3, dtype=np.uint8)
        truth[[0, 90, 99]] = 2
        report = digits._stats(ranks, truth)
        self.assertEqual(report['correct'], 97)
        self.assertEqual(report['coverage']['90'], dict(kept=90, correct=89, risk=1/90))
        self.assertEqual(report['coverage']['99'], dict(kept=99, correct=97, risk=2/99))
        self.assertEqual(report['coverage']['100']['risk'], .03)
        mask = np.frombuffer(b64decode(report['error_bits_le_base64']), np.uint8)
        np.testing.assert_array_equal(np.unpackbits(mask, bitorder='little')[:100], truth != 3)
        flagged = digits._review(dict(learned=ranks, hand=ranks), truth)
        self.assertEqual([v['index'] for v in flagged], [0, 90, 99])
        self.assertEqual(flagged[0], dict(index=0, predicted=3, official=2, hand=3, margin=6))

    def test_decisions(self):
        pairs = dict(random=dict(gain=.20, se=.01), hand=dict(gain=0., se=.01))
        self.assertTrue(digits._decision(.90, pairs)['passed'])
        self.assertFalse(digits._decision(.8999, pairs)['passed'])
        pairs['hand']['se'] = .015
        self.assertFalse(digits._decision(.90, pairs)['passed'])
        pairs['hand']['se'] = 0.
        pairs['random']['gain'] = .02
        self.assertFalse(digits._decision(.90, pairs)['passed'])

    def test_decode_only_after_predictions(self):
        events = []
        original = digits.idx._idx

        def decode(raw, n, images):
            if n == digits.SIZES['smoke'][1] and not images:
                events.append('truth')
            return original(raw, n, images)

        def select(x, y, count, seed):
            self.assertEqual(x.shape, (digits.SIZES['smoke'][0], 49))
            self.assertEqual(y.shape, (digits.SIZES['smoke'][0],))
            events.append('select')
            return tuple(range(count))

        class Stub:
            def scores(self, query):
                events.append('forecast')
                return np.ones((len(query), 256), np.int64)

        def fit(name, x, y, groups, alphabet):
            self.assertEqual(x.shape, (digits.SIZES['smoke'][0], 784))
            self.assertEqual(y.shape, (digits.SIZES['smoke'][0],))
            self.assertEqual(alphabet, 2)
            events.append(name)
            return Stub()

        with patch.object(digits.idx, '_idx', side_effect=decode):
            record = digits.run('smoke', 101, fit, select)
        self.assertEqual(events, ['select']*16 + [
            'learned', 'forecast', 'forecast', 'random', 'forecast', 'forecast',
            'hand', 'forecast', 'forecast', 'truth'])
        self.assertIsNone(record['decision'])
        self.assertEqual(record['methods']['hand']['bits_per_byte'], 8.)
        self.assertEqual(len(record['high_margin_disagreements']), 20)
        self.assertLess(len(json.dumps(record, allow_nan=False)), 50000)


if __name__ == '__main__':
    unittest.main()
