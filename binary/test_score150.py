"""Check pairing, penalty denominators and units of inference for 150."""

import json
import unittest

import numpy as np

from binary import score150 as study


class ScoreTest(unittest.TestCase):
    def test_paired_penalties_and_denominators(self):
        hits = np.zeros((2, 10, 6, 5), bool)
        flags = np.zeros_like(hits)
        hits[1, 2, 0] = [1, 1, 0, 0, 0]
        hits[1, 2, 5] = [1, 0, 1, 1, 0]
        flags[1, 2, 0] = [0, 1, 0, 0, 0]
        flags[1, 2, 5] = [1, 0, 1, 0, 1]
        out = study.summarize(hits, flags)
        json.dumps(out, allow_nan=False)
        for row, n in [(out, 100), (out["by_set"][1], 50), (out["by_animal"]["dog"], 10)]:
            self.assertEqual(row["attempts_per_method"], n)
            self.assertEqual(row["flagged"]["map"], 3)
            self.assertEqual(row["flagged_hits"]["map"], 2)
            self.assertEqual(row["raw"]["right"]["map"], 3)
            self.assertEqual(row["clean"]["right"]["map"], 1)
            raw, clean = (row[s]["gains"]["full"] for s in ("raw", "clean"))
            self.assertEqual((raw["gained"], raw["lost"], raw["net"]), (2, 1, 1))
            self.assertEqual((raw["gained_rate"], raw["lost_rate"], raw["rate"]), (2/n, 1/n, 1/n))
            self.assertEqual((clean["gained"], clean["lost"], clean["net"]), (1, 1, 0))

    def test_only_the_set_signs_decide(self):
        hits = np.zeros((7, 10, 6, 1), bool)
        hits[:6, 0, 5] = True
        flags = np.zeros_like(hits)
        flags[0, 0, 5] = True
        out = study.summarize(hits, flags)
        raw = out["raw"]["gains"]["ink"]
        self.assertEqual((raw["sets_helped"], raw["sets_hurt"], raw["sets_tied"]), (6, 0, 1))
        self.assertEqual((raw["set_sign_p"], raw["animal_sign_p"]), (2/64, 1))
        for score, passes in (("raw", True), ("clean", False)):
            gains = out[score]["gains"]
            self.assertEqual(tuple(gains), ("full", "fast", "random", "ink", "shuffled"))
            for gain in gains.values():
                self.assertIs(gain["supported"], passes)

    def test_net_direction_and_ties(self):
        hits = np.zeros((10, 10, 6, 1), bool)
        flags = np.zeros_like(hits)
        hits[:9, 0, 5] = True
        hits[9, :, 1] = True
        hits[:, :, 3] = True
        hits[:, :, 4] = hits[:, :, 5]
        hits[:, :, 0] = hits[:, :, 5]
        hits[:, 0, 2] = True
        gains = study.summarize(hits, flags)["raw"]["gains"]
        self.assertEqual(gains["fast"]["set_sign_p"], 22/1024)
        self.assertEqual(gains["fast"]["net"], -1)
        self.assertEqual(gains["random"]["net"], -1)
        self.assertEqual(gains["ink"]["sets_hurt"], 10)
        self.assertEqual(gains["shuffled"]["sets_tied"], 10)
        self.assertEqual(gains["shuffled"]["set_sign_p"], 1)
        self.assertFalse(any(g["supported"] for g in gains.values()))

    def test_invalid_shape_or_dtype(self):
        for shape in [(10, 6, 2), (0, 10, 6, 2), (1, 9, 6, 2), (1, 10, 4, 2), (1, 10, 6, 0)]:
            x = np.zeros(shape, bool)
            with self.assertRaises(ValueError):
                study.summarize(x, x)
        x = np.zeros((2, 10, 6, 1), bool)
        for a, b in [(x, x[:1]), (x.astype(int), x), (x, x.astype(float))]:
            with self.assertRaises(ValueError):
                study.summarize(a, b)


if __name__ == "__main__":
    unittest.main()
