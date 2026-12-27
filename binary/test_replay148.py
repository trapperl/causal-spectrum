"""Offline replay checks with synthetic images and published score totals."""

from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import numpy as np

from binary import judge146, replay147, replay148, strokes146 as s


class ReplayTest(unittest.TestCase):
    def test_swaps_preserve_order_and_exclude_prior_slices(self):
        for smoke, first, middle, stop in [(True, 1374, 1376, 1384), (False, 77880, 77884, 77892)]:
            # Encode the source row number in the first 17 dots.
            bits = np.arange(stop)[:, None] >> np.arange(17) & 1
            data = np.full((stop, 784), 99, np.uint8)
            data[:, :17] += bits.astype(np.uint8)
            with patch.object(np, "load", return_value=data):
                swaps, decoys = replay148.swaps(".", smoke)
            self.assertEqual(swaps.shape, (10, middle-first, 28, 28))
            self.assertEqual(decoys.shape, (10, 8, 28, 28))
            for i, (a, b) in enumerate(zip(swaps, decoys, strict=True)):
                r = np.random.default_rng(i).permutation(stop)
                actual = np.concatenate([a, b]).reshape(stop-first, -1)
                self.assertEqual(actual.dtype, np.uint8)
                np.testing.assert_array_equal(actual[:, :17], bits[r[first:stop]])
                self.assertFalse(actual[:, 17:].any())
            with patch.object(np, "load", return_value=data[:-1]), self.assertRaises(ValueError):
                replay148.swaps(".", smoke)

    def test_full_replays_all_modes_and_grades_only_local(self):
        record = replay147._reference()
        row = record["8"]
        data = np.zeros((10, 1024, 28, 28), bool)
        for i in range(10):
            data[i, :, i] = True
        expected = np.zeros((10, 4, 80, 28, 28), np.uint8)
        for i in range(10):
            for key in range(4):
                expected[i, key, :, i, key] = 1
        row["digest"] = sha256(expected.tobytes()).hexdigest()

        def draw(x, donor, uniforms):
            i = int(x[0].sum(1).argmax())
            self.assertEqual(int(donor[0].sum()), 9*1024*784)
            rng = np.random.default_rng(146200+i)
            np.testing.assert_array_equal(uniforms, rng.integers(s.SCALE, size=(80, 28, 28)))
            return expected[i]

        def predict(images):
            i = int(images[0].sum(1).argmax())
            np.testing.assert_array_equal(images, expected[i, 0])
            right = row["each"][s.ANIMALS[i]]["right"]["local"]
            return np.where(np.arange(80) < right, i, -1)

        with patch.object(replay147, "_reference", return_value=record), patch.object(
                s, "load_split", return_value=(data, None, (8, 32, 128), 1024)), patch.object(
                s, "draw", side_effect=draw), patch.object(judge146, "make_judge") as judge:
            judge.return_value.predict.side_effect = predict
            train, baselines, uniforms, audit = replay148.replay(".")
            self.assertEqual(train.dtype, np.uint8)
            np.testing.assert_array_equal(train, data[:, :8])
            np.testing.assert_array_equal(baselines, expected[:, 0])
            self.assertEqual(uniforms.dtype, np.int64)
            self.assertEqual(uniforms.shape, (10, 80, 28, 28))
            self.assertEqual((audit["right"], audit["total"]), (404, 800))
            json.dumps(audit, allow_nan=False)
            judge.return_value.predict.side_effect = lambda _: np.full(80, -1)
            with self.assertRaisesRegex(ValueError, "bird local"):
                replay148.replay(".")
            expected[9, 3, 79, 0, 0] = 1
            judge.reset_mock()
            with self.assertRaisesRegex(ValueError, "digest"):
                replay148.replay(".")
            judge.assert_not_called()

    def test_smoke_does_not_certify_real_results(self):
        data = np.zeros((1432, 784), np.uint8)
        with patch.object(np, "load", return_value=data), patch.object(
                replay147, "_reference") as reference, patch.object(
                s, "draw", return_value=np.zeros((4, 6, 28, 28), np.uint8)):
            _, _, uniforms, audit = replay148.replay(".", smoke=True)
        reference.assert_not_called()
        self.assertFalse(audit["checked"])
        self.assertEqual(audit["total"], 60)
        for i, u in enumerate(uniforms):
            rng = np.random.default_rng(146100+i)
            np.testing.assert_array_equal(u, rng.integers(s.SCALE, size=(6, 28, 28)))


if __name__ == "__main__":
    unittest.main()
