"""070. Check data boundaries, integer controls and paired scoring without MNIST."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import shared_digits as digits


class Digits(unittest.TestCase):
    def test_pins_before_inflate_and_no_symlinks(self):
        folder = digits.DATA.parent
        folder.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp:
            base = Path(tmp)
            blob = gzip.compress(b'IDX', mtime=0)
            pins = {k: (len(blob), sha256(blob).hexdigest()) for k in digits.FILES}
            for name in pins:
                (base/name).write_bytes(blob)
            with patch.object(digits, 'DATA', base), patch.object(digits, 'FILES', pins):
                self.assertEqual(digits._staged(), dict.fromkeys(pins, b'IDX'))
                last = base / list(pins)[-1]
                last.write_bytes(b'!' + blob[1:])
                with patch.object(gzip, 'decompress', side_effect=AssertionError('Early inflation')):
                    with self.assertRaisesRegex(ValueError, 'SHA-256'):
                        digits._staged()
                last.unlink()
                last.symlink_to(next(iter(pins)))
                with self.assertRaisesRegex(ValueError, 'linked'):
                    digits._staged()

    def test_idx(self):
        b = struct.pack('>4I', 2051, 1, 28, 28)+bytes([127, 128])*392
        self.assertEqual(digits._idx(b, 1, True).tolist(), [[0, 1]*392])
        for bad in (b[:-1], b+b'x', b[:7]+b'\x02'+b[8:], b[::-1]):
            with self.assertRaises(ValueError):
                digits._idx(bad, 1, True)
        with self.assertRaises(ValueError):
            digits._idx(struct.pack('>2IB', 2049, 1, 10), 1, False)

    def test_groups_and_no_test_feedback(self):
        groups = digits._groups(1)
        self.assertEqual(len(groups), 145)
        self.assertTrue(all(len(set(g)) == 16 for g in groups[:81]))
        self.assertEqual(set().union(*groups[:81]), set(range(784)))
        center = set(np.arange(784).reshape(28, 28)[2:26, 2:26].ravel())
        for i in [81, 113]:
            self.assertEqual(set().union(*groups[i:i+32]), center)

        logs = []
        class Stub:
            def scores(self, x):
                logs.append('predict')
                return np.zeros((len(x), 10), dtype=np.int64)

        def fit(name, x, y, tables, alphabet, classes):
            self.assertEqual((alphabet, classes), (2, 10))
            self.assertEqual(len(tables), 784 if name == 'single' else 145)
            self.assertEqual(x.shape, (640, 784))
            self.assertEqual(np.bincount(y).tolist(), [64]*10)
            logs.append(name)
            return Stub()

        idx = digits._idx

        def track(raw, n, images):
            if not images and n == 160:
                logs.append('score')
            return idx(raw, n, images)

        with patch.object(digits, '_idx', side_effect=track):
            result = digits.run('smoke', 1, fit)
        self.assertEqual(logs, ['joint', 'predict', 'single', 'predict', 'shuffled', 'predict', 'score'])
        self.assertIsNone(result['decision'])
        self.assertEqual(result['methods']['joint']['correct'], 16)
        self.assertEqual(result['methods']['centroid']['correct'], 160)
        json.dumps(result, allow_nan=False)

    def test_centroid_ties_counts_and_decisions(self):
        y = np.arange(10)
        x = np.eye(10, dtype=np.uint8)
        query = np.concatenate((x, np.zeros_like(x[:1])))
        self.assertEqual(digits._centroid(x, y, query).tolist(), [*range(10), 0])
        y = np.tile(y, 10)
        zero = np.zeros_like(y)
        answers = dict(joint=y, single=zero, shuffled=zero, centroid=zero)
        report = digits._report(y, answers, True)
        self.assertTrue(report['decision']['passed'])
        self.assertEqual(report['paired_vs_joint']['single']['joint_only'], 90)
        self.assertAlmostEqual(report['paired_vs_joint']['single']['gain'], .9)
        self.assertEqual(report['methods']['single']['confusion_truth_by_prediction'][2][0], 10)
        answers['centroid'] = y
        self.assertFalse(digits._report(y, answers, True)['decision']['passed'])


if __name__ == '__main__':
    unittest.main()
