"""Offline free-sampling checks for experiment 149."""

from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from binary import draw149, strokes146 as strokes


class DrawTest(unittest.TestCase):
    def test_shared_thresholds_and_own_causal_past(self):
        class Left:
            def step(self, place, query):
                # A one-dot intervention at the start propagates along one
                # method's first row only. Equality to the threshold is blank.
                p = np.where(query & 1, strokes.SCALE-1, 0)
                if not place:
                    p[:] = 500000
                    p[2] += 1
                return p, (query & 1) == 1

        u = np.full((2, 28, 28), 500000, np.int64)
        u[1, 0, 0] -= 1
        images, gates = draw149.draw(Left(), u)
        expected = np.zeros((3, 2, 28, 28), np.uint8)
        expected[2, :, 0] = expected[:, 1, 0] = 1
        np.testing.assert_array_equal(images, expected)
        expected[:, :, 0, 0] = 0
        np.testing.assert_array_equal(gates, expected)
        with self.assertRaises(ValueError):
            draw149.draw(Left(), u.astype(np.int32))

    def test_paired_animal_signs_and_gates(self):
        images = np.zeros((10, 3, 5, 28, 28), np.uint8)
        images[:8, 2, :, 0, 0] = 1
        gates = images.astype(bool)
        gates[:, 0, 0, 0, 0] = True
        hits = np.zeros(images.shape[:3], bool)
        hits[:8, 2] = True
        hits[8, 0, 0] = True
        hits[:, 1] = hits[:, 2]
        report = draw149._score(images, gates, hits, ~hits)
        self.assertEqual(report["attempts_per_method"], 50)
        self.assertEqual(report["gains"]["local"], dict(gained=40, lost=1, net=39,
                         animals_helped=8, animals_hurt=1, animals_tied=1, animal_sign_p=20/512))
        self.assertEqual(report["gains"]["coarse"]["animal_sign_p"], 1)
        self.assertEqual(report["blank"]["exact"], 10)
        self.assertEqual(report["rejected"]["local"], 49)
        self.assertEqual(report["changes"]["exact"]["changed_drawings"], 40)
        self.assertEqual(report["changes"]["exact"]["distant_dots"], 40)
        self.assertEqual(report["changes"]["local"]["eligible_dots"], 10)
        self.assertEqual(report["changes"]["local"]["distant_dots"], 0)

    def test_real_smoke_with_virtual_judge_bank(self):
        rng = np.random.default_rng(15)
        train = (rng.random((10, 8, 28, 28)) < .15).astype(np.uint8)

        def reference(path, **kwargs):
            row = np.zeros((28, 28), np.uint8)
            row[strokes.ANIMALS.index(path.stem)] = 255
            return np.broadcast_to(row, (1200, 28, 28))

        with patch.object(np, "load", side_effect=reference), \
                patch.object(draw149.sheet149, "render") as render:
            result = draw149.run(Path("."), Path("out"), train, smoke=True)
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["local_replay"])
        self.assertEqual(result["seed_base"], 149100)
        self.assertEqual(result["attempts_per_method"], 60)
        render.assert_called_once()
        path, drawings, hits = render.call_args.args
        self.assertEqual(path, Path("out/drawings.png"))
        self.assertEqual(drawings.shape, (10, 3, 6, 28, 28))
        self.assertEqual(hits.shape, (10, 3, 6))
        self.assertEqual(result["digest"], sha256(drawings).hexdigest())
        for j, key in enumerate(draw149.MODES):
            self.assertEqual(result["right"][key], int(hits[:, j].sum()))
            for field in ("right", "blank", "rejected"):
                self.assertEqual(result[field][key], sum(a[field][key] for a in result["each"].values()))
            self.assertGreater(result["changes"][key]["eligible_dots"], 0)
        self.assertEqual(result["changes"]["local"]["changed_drawings"], 0)

    def test_fail_closed_before_judging(self):
        train = np.zeros((10, 8, 28, 28), np.uint8)
        wrong = np.zeros((4, 6, 28, 28), np.uint8)
        wrong[:, :, 0] = 1
        with patch.object(strokes, "draw", return_value=wrong), \
                patch.object(draw149.judge146, "make_judge") as make_judge:
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                draw149.run(Path("."), Path("."), train, smoke=True)
            make_judge.assert_not_called()


if __name__ == "__main__":
    unittest.main()
