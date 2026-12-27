"""Controls and end-to-end smoke tests for unselected drawings."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from binary import draw146, strokes146 as s


class DrawTest(unittest.TestCase):
    def test_exact_paired_decisions(self):
        self.assertEqual(s.sign_p(0, 0), 1)
        self.assertEqual(s.sign_p(9, 1), 22/1024)
        self.assertEqual(s.sign_p(1, 9), 22/1024)
        self.assertEqual(s.sign_p(6, 4), 772/1024)
        self.assertEqual(s.sign_p(400, 400), 1)
        hits = np.zeros((4, 10, 80), dtype=bool)
        hits[2, 0, 0] = True
        out = draw146._score(hits)
        self.assertEqual(s.decision(out["gains"], "net"), dict(ahead=True, supported=False))
        hits[2, :, 0] = True
        out = draw146._score(hits)
        self.assertEqual(s.decision(out["gains"], "net"), dict(ahead=True, supported=True))
        hits[1] = hits[2]
        out = draw146._score(hits)
        self.assertEqual(s.decision(out["gains"], "net"), dict(ahead=False, supported=False))

    def test_no_target_leak_and_all_drawings_scored(self):
        # Real code paths on tiny virtual files. Each class has its own stripe.
        def data(path, **kwargs):
            row = np.zeros((28, 28), np.uint8)
            row[2*s.ANIMALS.index(path.stem)] = 255
            return np.broadcast_to(row, (1530, 28, 28))

        actual = s.draw
        calls = []

        def inspect(x, donor, uniforms):
            i = len(calls) % 10
            self.assertEqual(int(donor[0].sum()), 9*32*784)
            pool = sum(s._counts(s.contexts(a), a, s.CODES)
                       for a in (data(Path(name))[:32] > 0 for name in s.ANIMALS
                                 if name != s.ANIMALS[i]))
            np.testing.assert_array_equal(pool, donor)
            if len(calls) >= 10:
                np.testing.assert_array_equal(uniforms, calls[i])
            calls.append(uniforms.copy())
            batch = actual(x, donor, uniforms)
            batch[:, 0] = 0
            return batch

        with TemporaryDirectory() as tmp, patch.object(np, "load", side_effect=data), \
                patch.object(s, "draw", side_effect=inspect):
            out = draw146.run(Path(tmp), Path(tmp), smoke=True)
            self.assertTrue((Path(tmp)/"drawings.png").is_file())
        self.assertEqual(len(calls), 20)
        self.assertEqual(out["human_right"], 160)
        json.dumps(out, allow_nan=False)
        for row in out["by_size"].values():
            self.assertEqual(row["attempts_per_method"], 60)
            for mode, right in row["right"].items():
                self.assertLessEqual(right, 50)
                self.assertEqual(right, sum(v["right"][mode] for v in row["each"].values()))
                for animal in row["each"].values():
                    self.assertGreaterEqual(animal["attempts"][mode]["rejected"], 1)
            for mode, gain in row["gains"].items():
                self.assertEqual(gain["net"], row["right"]["aligned"]-row["right"][mode])


if __name__ == "__main__":
    unittest.main()
