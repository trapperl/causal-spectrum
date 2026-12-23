"""071. Boundary conditions, causal windows, integer baselines and holdout guards."""
import json
from math import log2
import unittest
from unittest.mock import patch

import numpy as np

import shared_letters as ex


class Letters(unittest.TestCase):
    def test_windows_restart_and_truth_affects_only_later_contexts(self):
        a = ex._normalize(b'  !ABCDEFGH---XYZ  234')
        self.assertEqual(a, b'abcdefgh xyz')
        x, y = ex._examples([a, b'abcdefghi'])
        self.assertEqual(x.shape, (5, 8))
        self.assertEqual(y.tolist(), [0, 24, 25, 26, 9])
        self.assertEqual(x[0].tolist(), list(range(1, 9)))
        np.testing.assert_array_equal(x[0], x[-1])
        changed, new = ex._examples([a[:8]+b't'+a[9:]])
        np.testing.assert_array_equal(changed[0], x[0])
        self.assertNotEqual(new[0], y[0])
        self.assertNotEqual(changed[1, -1], x[1, -1])

    def test_training_only_counts_and_overlap(self):
        train = [b'zzzzzzabc', b'yyyyyyabd']
        test = [b'zzzzzzabz', b'cyyyyyyab']
        x, y = ex._examples(train)
        query, _ = ex._examples(test)
        votes = ex._controls(x, y, query)
        self.assertEqual(votes['unigram'][0, 3], 2)
        self.assertEqual(votes['trigram'][0, 4], 2)
        self.assertEqual(votes['trigram'][0, 26], 1)
        self.assertTrue((votes['trigram'][1] == 1).all())
        self.assertEqual(ex._overlap(train, test, 8).tolist(), [True, False])

    def test_teacher_forcing_and_shuffle(self):
        calls, targets, inputs = [], [], []
        train, test, _ = ex._load('smoke')
        self.assertFalse(set(test).intersection(ex.HOLDOUT))
        self.assertEqual(len(train), 4)

        class Fixed:
            def scores(self, query):
                inputs.append(query.copy())
                return np.ones((len(query), 27), dtype=np.int64)

        def fit(name, x, y, groups, alphabet, classes):
            calls.append(name)
            targets.append(y)
            self.assertEqual((alphabet, classes), (27, 27))
            self.assertEqual(len(x), sum(len(d)-8 for d in train))
            expected = [(i,) for i in range(8)] if name == 'single' else [
                tuple(range(i, 8)) for i in range(7, -1, -1)]
            self.assertEqual(groups, expected)
            return Fixed()

        report = ex.run('smoke', 101, fit)
        self.assertEqual(calls, ['single', 'shuffled', 'joint'])
        np.testing.assert_array_equal(targets[0], targets[2])
        self.assertFalse(np.array_equal(targets[0], targets[1]))
        np.testing.assert_array_equal(np.sort(targets[0]), np.sort(targets[1]))
        query, _ = ex._examples(test.values())
        for rows in inputs[:3]:
            np.testing.assert_array_equal(rows, query)
        self.assertEqual(inputs[3].shape, (1, 8))
        self.assertIsNone(report['decision'])
        self.assertAlmostEqual(report['methods']['joint']['pooled']['bits_per_char'], log2(27))
        self.assertEqual(report['context_overlap']['8']['eligible'], len(query))
        self.assertLess(len(json.dumps(report, allow_nan=False)), 50*1024)

    def test_paired_gain_strict_threshold(self):
        def result(bits):
            return dict(pooled=dict(bits_per_char=bits),
                        documents={f: dict(bits_per_char=bits) for f in ex.HOLDOUT})
        out = dict(joint=result(3.0), single=result(3.5))
        self.assertFalse(ex._compare(out, True)['decision']['passed'])
        out['joint'] = result(2.9)
        comparison = ex._compare(out, True)
        self.assertTrue(comparison['decision']['passed'])
        self.assertEqual(comparison['family_sensitivity']['single']['n'], 5)
        out['single'] = result(2.9)
        self.assertFalse(ex._compare(out, True)['decision']['passed'])

    def test_bad_digest_stops_before_fit(self):
        original = ex.Path.read_bytes

        def read(path):
            return original(path)+(b'!' if path.suffix == '.md' else b'')

        with patch.object(ex.Path, 'read_bytes', read), self.assertRaisesRegex(ValueError, 'digest'):
            ex.run('smoke', 5, None)
