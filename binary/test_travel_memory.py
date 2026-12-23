"""065. Integer medians, sign preservation and portable memory."""
from base64 import b64decode
import json
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
import direct_memory as signs
import travel_memory as mem


class TravelMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(15_111_305)
        cls.x = rng.integers(-1000, 1001, (128, 16), dtype=np.int32)
        cls.query = rng.integers(-1000, 1001, (16, 16), dtype=np.int32)
        cls.y = rng.integers(-1500, 1501, (128, 2, 2), dtype=np.int32)
        cls.y[0, 0] = [-32768, 32767]

    def test_middle_values_and_signs(self):
        for cuts in (1, 7):
            bank = mem.fit(self.x, self.y, cuts)
            direct = signs.fit(self.x, self.y > 0, cuts)
            np.testing.assert_array_equal(bank.keys, direct.keys)
            costs = signs.distance(direct, self.query)
            expect = np.empty((16, 2, 2, 2), np.int16)
            for i, row in enumerate(costs):
                for j, start in enumerate((0, 64)):
                    ids = sorted(range(start, start+64), key=row.__getitem__)[:15]
                    expect[i, :, j] = np.sort(self.y[ids], axis=0)[7]
            with patch.object(Ranker, '__call__', side_effect=AssertionError('Float quantizer')):
                rank = Ranker()
                pred = bank.predict(self.query, rank)
            self.assertEqual(rank.count, 128*16)
            np.testing.assert_array_equal(pred, expect, strict=True)
            np.testing.assert_array_equal(pred > 0, direct.predict(self.query))

    def test_ties_zeros_and_actions(self):
        x = np.zeros_like(self.x)
        y = np.full_like(self.y, -13)
        y[:8, :, 0] = 201
        y[:7, :, 1] = 77
        y[7, :, 1] = 0
        y[15:64] = 99
        y[64:, :, 1] = 71
        pred = mem.fit(x, y).predict(x[:1])
        np.testing.assert_array_equal(pred[0, 0], [[201, 0], [-13, 71]])
        np.testing.assert_array_equal(pred > 0, signs.fit(x, y > 0).predict(x[:1]))

    def test_compact_roundtrip(self):
        for cuts, width in ((1, 2), (7, 6)):
            bank = mem.fit(self.x, self.y, cuts)
            obj = json.loads(json.dumps(bank.export()))
            self.assertEqual(len(b64decode(obj['keys'])), 128*width)
            self.assertEqual(b64decode(obj['labels']), self.y.astype('<i2').tobytes())
            restored = mem.Memory.restore(obj)
            np.testing.assert_array_equal(restored.keys, bank.keys, strict=True)
            np.testing.assert_array_equal(restored.labels, bank.labels, strict=True)
            np.testing.assert_array_equal(restored.predict(self.query), bank.predict(self.query))
            self.assertEqual(restored.export(), obj)

    def test_invalid_training_and_export(self):
        for x, y in ((self.x.astype(float), self.y), (self.x, self.y.astype(float)),
                     (self.x, self.y > 0), (self.x, self.y+1), (self.x, self.y-1),
                     (self.x, self.y[:, :, 0]), (self.x[:28], self.y[:28])):
            with self.assertRaises(ValueError):
                mem.fit(x, y)
        bank = mem.fit(self.x, self.y)
        with self.assertRaises(ValueError):
            bank.predict(self.query.astype(float))
        obj = bank.export()
        for key, bad in [('n', 126), ('k', 14), ('labels', ''), ('keys', '?'),
                         ('thresholds', [[0.]]*16), ('thresholds', [[7,6,5,4,3,2,1]]*16)]:
            with self.assertRaises(ValueError):
                mem.Memory.restore({**obj, key: bad})

    def test_cuda_distances_and_medians(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        rank = Ranker(torch, True)
        for cuts in (1, 7):
            bank = mem.fit(self.x, self.y, cuts)
            np.testing.assert_array_equal(bank.predict(self.query, rank), bank.predict(self.query))
        self.assertEqual(rank.count, 2*128*16)


if __name__ == '__main__':
    unittest.main()
