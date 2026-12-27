"""Unit checks. Only the separate development simulator generates floating signals."""

import json
import unittest

import numpy as np

import body_plant
from body_spectrum_ear import fit


class EarTests(unittest.TestCase):
    def test_discovers_interior_rank_and_reverses_with_supervision(self):
        a = [[9, 4, 1], [1, 9, 3]]
        b = a[::-1]
        ear = fit([a, b], [-11, 6])
        self.assertEqual(ear.audit()["selected_ranks"], [1])
        self.assertEqual(ear.hear(a), -11)
        self.assertEqual(ear.hear(b), 6)
        self.assertEqual(fit([a, b], [6, -11]).hear(a), 6)
        self.assertEqual(ear.hear(a, collapse=True), 0)
        self.assertEqual(ear.hear([a[0], a[0]]), 0)
        self.assertEqual(ear.hear([[0] * 3] * 2), 0)

    def test_exact_proportions_not_support(self):
        a = [[8, 6], [3, 2]]
        b = a[::-1]
        c = [a[0], a[0]]
        ear = fit([a] * 3 + [b] * 3 + [c] * 6, [9, 9, 8, 8, 8, 9] + [9, 9, 8] * 2)
        report = json.loads(json.dumps(ear.audit()))
        self.assertEqual(len(report["classes"]), 2)
        self.assertEqual(report["merged"], 4)
        self.assertEqual([ear.hear(x) for x in (a, b, c)], [9, 8, 9])
        self.assertEqual(sum(row[3] for row in report["rows"]), 24)

    def test_bad_inputs(self):
        for sounds, ticks in (([], []), ([[[1], [2]]], []),
                              ([[[1], [2]], [[1, 2], [1, 2]]], [3, 4])):
            with self.assertRaises(ValueError):
                fit(sounds, ticks)

    def test_development_knocks(self):
        rng = np.random.default_rng(218)
        sides = rng.choice([-1, 1], 512)
        sounds = [body_plant.knock(rng, s) for s in sides]
        # Signed integer labels stand in for different measured effects.
        ticks = [-17 if s == 1 else 23 for s in sides]
        ear = fit(sounds, ticks)
        report = ear.audit()
        self.assertTrue(report["merged"])
        self.assertEqual(report["separated_disagreements"], report["total_disagreements"])
        for rank, i, j in report["witnesses"]:
            self.assertNotEqual(ticks[i], ticks[j])
            self.assertIn(rank, report["selected_ranks"])
        for side in (-1, 1):
            for _ in range(32):
                wave = body_plant.knock(rng, side)
                self.assertEqual(ear.hear(wave), -17 if side == 1 else 23)
                self.assertEqual(ear.hear(wave), ear.hear(np.roll(wave, 5, axis=1)))


if __name__ == "__main__":
    unittest.main()
