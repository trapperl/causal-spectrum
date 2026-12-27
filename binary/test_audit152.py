"""Exercise both pass labels and the three matched overlap sources on tiny banks."""
import json
import unittest
import numpy as np

from binary import audit152
from binary.overlap147 import SCALE


class TinyJudge:
    def predict(self, images):
        y = images[:, :10, 0].argmax(axis=1)
        y[images[:, 20, 15] == 1] = -1
        return y


def drawings(attempts=4):
    x = np.zeros((10, attempts, 28, 28), np.uint8)
    for i in range(10):
        x[i, :, i, 0] = 1
    x[:, :, 12, 10:14] = 1
    repaired = np.broadcast_to(x, (2, 2, *x.shape)).copy()
    repaired[0, 0, :, 0, 20, 15] = 1
    repaired[0, 1, :, :2, 20, 15] = 1
    repaired[1, 0, :, :, 20, 15] = 1
    repaired[1, 1, :, -1, 20, 15] = 1
    # Earlier final is visibly far from both banks.
    repaired[1, 1, :, :, 14:18, 15:20] = 1
    half = x[:, :2].copy()
    empty = np.zeros_like(half)
    return x, repaired, np.concatenate([half, empty], axis=1), empty, TinyJudge()


class AuditTest(unittest.TestCase):
    def test_matched_halves_and_stages(self):
        features = audit152.extract(*drawings())
        self.assertNotIn("right", json.dumps(features))
        summary, labels, near = audit152.report(json.loads(json.dumps(features)))
        self.assertEqual(set(labels), set(audit152.FINAL))
        self.assertEqual(set(near), set(labels))
        self.assertTrue(near["draft"].all())
        self.assertFalse(near["earlier"].any())
        self.assertEqual(np.sum(labels["surrounding"] == -1), 20)
        self.assertEqual([summary["stages"][k]["right"] for k in audit152.STAGES],
                         [40, 20, 30, 30, 0])
        src = summary["sources"]["draft"]
        self.assertEqual(src["training"]["exact"], 40)
        self.assertEqual(src["training_excess"]["rate_50"], .5)
        self.assertEqual(src["matched_training"]["exact_rate"], .5)
        self.assertEqual(src["penalized_right"], 0)
        self.assertEqual(summary["sources"]["earlier"]["excess_change_vs_draft"]["rate_50"], -.5)
        p = summary["paired"]
        self.assertEqual(p["surrounding_vs_surrounding_1"]["raw"]["lost"], 10)
        self.assertEqual(p["earlier_vs_draft"]["penalized"]["gained"], 30)
        self.assertEqual(p["earlier_vs_earlier_1"]["raw"]["gained"], 30)
        self.assertEqual(summary["by_animal"]["dog"]["stages"]["draft"]["right"], 4)
        result = json.dumps(summary, allow_nan=False)
        for private in ('"labels"', '"overlap"', '"id"'):
            self.assertNotIn(private, result)

    def test_invalid_prediction_or_banks(self):
        d, r, t, u, j = drawings()
        with self.assertRaises(ValueError):
            audit152.extract(d, r, t, u[:, :1], j)
        features = audit152.extract(d, r, t, u, j)
        features["overlap"][1][0][0][0] = SCALE + 1
        with self.assertRaises(ValueError):
            audit152.report(features)
        features["overlap"][1][0][0][0] = 0
        features["labels"]["earlier_1"][0][0] = 10
        with self.assertRaises(ValueError):
            audit152.report(features)
