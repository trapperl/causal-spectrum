"""Checks for nested validation and independent audit, using only smoke seed 120."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bias_scale import FRESH, SUITES, cases, evaluate, inputs, run, score, totals
from reuse_scale import PROBES, data


class BiasScaleTests(unittest.TestCase):
    def test_additional_words_leave_fit_and_checks_intact(self):
        before, labels = data(120, 256)
        words, observed = inputs(120, 256)
        self.assertEqual(words[:2*PROBES], before)
        np.testing.assert_array_equal(observed, labels)
        self.assertEqual(len(words), 72)
        self.assertEqual(len(set(words)), 72)

    def test_pair_sampling_and_noise(self):
        # A two-rule bank has 6 non-pair rows and 10 pair candidates.
        _, random = inputs(120, 256)
        table = np.random.default_rng(120).integers(2, size=(16, 72), dtype=np.int8)
        trials = cases(120, random, table, 2)
        np.testing.assert_array_equal(trials['random'][0], random)
        self.assertIsNone(trials['random'][1])
        clean, audit = trials['clean']
        noisy, same = trials['noisy']
        np.testing.assert_array_equal(audit, same)
        self.assertEqual(set(map(bytes, np.hstack([clean, audit]))), set(map(bytes, table[6:])))
        for flips in np.split(clean != noisy, 2, axis=1):
            self.assertAlmostEqual(flips.mean(), .10, delta=.02)
        # Perfectly realizable episodes always admit a zero-error fit.
        row = evaluate(table, clean, audit)
        self.assertEqual(row['fit_errors'], 0)
        self.assertEqual(row['integer_checks'], 16)

    def test_selection_never_uses_fresh_or_audit_columns(self):
        table = np.zeros((2, 72), dtype=np.int8)
        table[1, 24:] = 1
        labels = np.zeros((3, 48), dtype=np.int8)
        audit = np.zeros((3, 24), dtype=np.int8)
        first = evaluate(table, labels, audit)
        labels[:, 24:] = 1
        second = evaluate(table, labels, 1-audit)
        self.assertEqual(first['winner_sha256'], second['winner_sha256'])
        self.assertEqual(first['good'], 3)
        self.assertEqual(second['bad'], 3)
        self.assertEqual(second['fresh_errors'], 72)
        self.assertEqual(second['clean_disagreements'], 72)

    def test_nested_exact_copies_and_disjoint_audit(self):
        predictions = np.zeros((4, 72), dtype=np.int8)
        labels = np.zeros((4, 48), dtype=np.int8)
        # Two fit errors disappear when the first six positions are replaced.
        labels[0, [0, 5]] = 1
        # Later fresh errors appear at the 12- and 18-fresh checks.
        labels[1, [24+6, 24+11]] = 1
        labels[2, [24+11, 24+12]] = 1
        # One fit error is always tolerated.
        labels[3, 23] = 1
        audit = np.zeros((4, 24), dtype=np.int8)
        audit[1, 1] = audit[3, 22] = 1
        row = score(predictions, labels, audit)
        self.assertEqual((row['good'], row['bad'], row['clean_disagreements']), (2, 2, 2))
        expected = [(1, 2), (2, 2), (2, 1), (1, 1), (1, 1)]
        for k, (good, bad) in zip(FRESH, expected):
            check = row['checks'][str(k)]
            self.assertEqual(check, dict(passed=good+bad, good_pass=good,
                                         bad_pass=bad, false_accepts=bad))
        pooled = totals([row, row])
        self.assertEqual(pooled['good'], 4)
        self.assertEqual(pooled['checks']['6']['passed'], 8)
        self.assertEqual(pooled['checks']['6']['false_accept_rate'], .5)
        null = totals([score(predictions, labels, None)])
        self.assertIsNone(null['good'])
        self.assertIsNone(null['clean_disagreements'])
        for check in null['checks'].values():
            self.assertIsNone(check['bad_pass'])
            self.assertEqual(check['false_accepts'], check['passed'])

    def test_suites_disjoint_no_overwrite(self):
        self.assertEqual(SUITES['smoke'], ([120], 256))
        self.assertEqual(SUITES['batch'], (list(range(121,126)), 65536))
        self.assertEqual(SUITES['confirm'], (list(range(126,136)), 65536))
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'summary.json'
            path.write_text('saved')
            with self.assertRaises(FileExistsError):
                run(path.parent, 'cpu', 'smoke')
            self.assertEqual(path.read_text(), 'saved')


if __name__ == '__main__':
    unittest.main()
