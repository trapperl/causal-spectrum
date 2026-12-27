"""Offline checks for the matched transfer comparison."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from binary import strokes146 as study


class StrokesTest(unittest.TestCase):
    def test_code_order_and_borders(self):
        x = np.random.default_rng(42).integers(2, size=(3, 6, 7), dtype=np.uint8)
        code = study.contexts(x)
        for n, y, z in np.ndindex(x.shape):
            expected = 0
            for bit, (dy, dx) in enumerate(study.NEAR):
                self.assertLess((dy, dx), (0, 0))
                if y+dy >= 0 and 0 <= z+dx < x.shape[2]:
                    expected |= int(x[n, y+dy, z+dx]) << bit
            self.assertEqual(code[n, y, z], expected)
        with self.assertRaises(ValueError):
            study.contexts(2*x)

    def test_local_fixed_point_and_misalignment(self):
        perm = study._permutation()
        np.testing.assert_array_equal(np.sort(perm), np.arange(1024))
        self.assertTrue(np.any(perm != np.arange(1024)))
        for i, j in enumerate(perm):
            self.assertEqual((i & 3, i.bit_count()), (int(j) & 3, int(j).bit_count()))
        x = np.array([[0], [1], [1]], dtype=np.uint8)
        zero = np.zeros_like(x, dtype=np.uint16)
        donor = np.zeros((2, 1024), dtype=np.int64)
        rows = dict(study._predict(x, zero, zero[:1], donor))
        expected = 200_000
        for weight in study.TRUST:
            expected = (2_000_000 + weight*expected + (3+weight)//2)//(3+weight)
        self.assertEqual(rows["local"].item(), expected)
        for p in rows.values():
            self.assertEqual(p.dtype.kind, "i")

    def test_draw_matches_each_modes_own_prefix(self):
        rng = np.random.default_rng(146)
        x = rng.integers(2, size=(8, 28, 28), dtype=np.uint8)
        other = rng.integers(2, size=(16, 28, 28), dtype=np.uint8)
        donor = study._counts(study.contexts(other), other, study.CODES)
        thresholds = rng.integers(study.SCALE, size=(6, 28, 28), dtype=np.int64)
        thresholds[0], thresholds[1] = 0, study.SCALE-1
        samples = study.draw(x, donor, thresholds)
        self.assertEqual(samples.shape, (4, 6, 28, 28))
        self.assertEqual(samples.dtype, np.uint8)
        self.assertTrue(samples[:, 0].all())
        self.assertFalse(samples[:, 1].any())
        self.assertFalse(np.array_equal(samples[2], samples[3]))
        code = study.contexts(x).reshape(len(x), -1)
        for mode, batch in zip(study.MODES, samples, strict=True):
            query = study.contexts(batch).reshape(len(batch), -1)
            chance = dict(study._predict(x.reshape(code.shape), code, query, donor))[mode]
            np.testing.assert_array_equal(batch, thresholds < chance.reshape(batch.shape))
        thresholds[0, 0, 0] = study.SCALE
        with self.assertRaises(ValueError):
            study.draw(x, donor, thresholds)

    def test_target_excluded_from_donors_and_control_signal(self):
        rng = np.random.default_rng(9)

        def stripes(n):
            return rng.integers(2, size=(n, 28, 1), dtype=np.uint8).repeat(28, axis=2)

        train = [stripes(16) for _ in range(3)]
        test = [stripes(7) for _ in range(3)]
        result = study.compare(train, test, (1, 4), donors=16)
        json.dumps(result, allow_nan=False)
        first = result["by_size"]["1"]
        for gain in first["gains"].values():
            self.assertGreater(gain["bits_saved"], 0)
        train[0][1:] ^= 1
        test[1][:] ^= 1
        changed = study.compare(train, test, (1,), donors=16)["by_size"]["1"]
        self.assertEqual(first["each"]["0"], changed["each"]["0"])
        self.assertNotEqual(first["each"]["2"]["bits_per_pixel"]["aligned"],
                            changed["each"]["2"]["bits_per_pixel"]["aligned"])

    def test_fresh_and_smoke_splits(self):
        rng = np.random.default_rng(31)
        data = rng.integers(256, size=(71656, 1), dtype=np.uint8)
        source = np.broadcast_to(data, (71656, 784))
        for smoke, start, count, donors in [(True, 1000, 16, 32), (False, 71400, 256, 1024)]:
            with patch.object(np, "load", return_value=source), patch.object(
                    study, "compare", return_value={}) as compare:
                study.run(".", smoke=smoke)
            train, test, _, _, names = compare.call_args.args
            for i in range(len(names)):
                r = np.random.default_rng(i).permutation(len(source))
                np.testing.assert_array_equal(train[i][:, 0, 0], data[r[1400:1400+donors], 0] >= 100)
                np.testing.assert_array_equal(test[i][:, 0, 0], data[r[start:start+count], 0] >= 100)


if __name__ == "__main__":
    unittest.main()
