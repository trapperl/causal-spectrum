"""Independent checks of matching, chance calibration and recognition scoring."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from binary import copies147 as study


class AuditTest(unittest.TestCase):
    def test_slices_do_not_touch_prior_test_or_each_other(self):
        # Mark every source by its position in that animal's permutation.
        def load(path, **kwargs):
            i = study.ANIMALS.index(path.stem)
            rows = np.arange(77880, dtype=np.uint32)
            code = np.unpackbits(rows.astype("<u4").view(np.uint8).reshape(-1, 4), axis=1)
            source = np.empty_like(code)
            source[np.random.default_rng(i).permutation(len(rows))] = code*255
            return np.tile(source, (1, 25))[:, :784]

        with patch.object(np, "load", side_effect=load):
            for smoke, start, end in [(True, 1080, 1374), (False, 75752, 77880)]:
                controls = study.controls(Path("."), smoke)
                for human, banks, donors in zip(*controls, strict=True):
                    data = np.concatenate([human, *banks, donors]).reshape(-1, 784)
                    ids = np.packbits(data[:, :32], axis=1).view("<u4").ravel()
                    np.testing.assert_array_equal(ids, np.arange(start, end))
                    self.assertEqual(banks.shape[:2], (8, 32 if smoke else 128))

    def test_mean_of_maxima_and_human_adjustment(self):
        scores = np.zeros((10, 9, 80), np.int32)
        scores[:, 0] = 600000
        scores[:, 1] = 800000
        humans = scores.copy()
        humans[:, 0] = 300000
        self.assertAlmostEqual(study._distribution(scores)["unused_mean"], .1)
        diff = study._preference(scores, humans)
        self.assertAlmostEqual(diff["adjusted_mean"], .3)
        self.assertEqual(diff["sign_p"], 2/1024)
        self.assertTrue(diff["supported"])
        self.assertFalse(study._preference(scores, scores)["supported"])
        self.assertFalse(study._preference(humans, scores)["supported"])

    def test_penalties_keep_the_original_denominator_and_disclose_chance(self):
        hit = np.array([[True, True, True, False]])
        values = np.zeros((1, 9, 4), np.int32)
        values[:, 0] = [500000, 800000, 499999, 900000]
        values[:, 1:5, 1] = 500000
        result = study._recognition(hit, values)
        r = result["by_cut"]["50"]
        self.assertEqual((result["attempts"], result["right"]), (4, 3))
        self.assertEqual((r["flagged"], r["retained_right"], r["flagged_right"]), (3, 1, 2))
        self.assertEqual((r["chance_loss"], r["excess_loss"]), (.5, 1.5))
        self.assertEqual(result["by_cut"]["80"]["retained_right"], 2)
        right = np.array([[True, False, False, True]])
        other = np.zeros_like(values)
        other[:, 0, 0] = 700000
        pair = study._paired(hit, right, values, other)
        self.assertEqual(pair["original_lead"], 1)
        self.assertEqual(pair["symmetric_lead"], 0)
        self.assertEqual(pair["unused_symmetric_lead"], .5)
        self.assertEqual(pair["local_clean_minus_other_all"], -1)
        self.assertEqual(pair["only_local_right"], 1)

    def test_target_and_donor_references_separate(self):
        train = np.zeros((10, 8, 28, 28), np.uint8)
        for i in range(10):
            train[i, :, 2*i] = 1
        x = np.repeat(train[:, :2, None], 4, axis=2).swapaxes(1, 2)
        x[:, 2] = np.roll(x[:, 2], 1, axis=0)
        controls = (np.zeros((10, 2, 28, 28), np.uint8),
                    np.zeros((10, 8, 8, 28, 28), np.uint8), np.zeros_like(train))
        real, donors = study.measure(train, {8: x}, controls)
        self.assertTrue((real[8][:, 0, 0] == study.SCALE).all())
        self.assertFalse(real[8][:, 2].any())
        self.assertTrue((donors[8][:, 0, 0] == study.SCALE).all())
        self.assertFalse(donors[8][:, 1].any())
        out = study.summarize(real, donors, {8: np.ones(x.shape[:3], bool)})
        aligned = out["by_size"]["8"]["aligned"]
        self.assertEqual(aligned["target_recognition"]["by_cut"]["50"]["retained_right"], 20)
        self.assertEqual(aligned["all_sources_recognition"]["by_cut"]["50"]["retained_right"], 0)
        json.dumps(out, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
