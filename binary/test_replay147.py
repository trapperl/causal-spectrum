"""Reproduction checks requiring no private files."""

from copy import deepcopy
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import numpy as np

from binary import draw146, judge146, replay147 as r, strokes146 as s


class ReplayTest(unittest.TestCase):
    def test_smoke_original_slices_thresholds_and_paired_scores(self):
        # Only the smoke training and reference slices contain ink.
        def source(path, **kwargs):
            i = s.ANIMALS.index(path.stem)
            x = np.zeros((1432, 28, 28), np.uint8)
            order = np.random.default_rng(i).permutation(len(x))
            x[order[1400:1432], i, :] = 255
            x[order[1040:1072], i+10, :] = 255
            return x

        original = judge146.InkJudge

        def reference(images, labels):
            self.assertEqual(images.shape, (320, 28, 28))
            np.testing.assert_array_equal(images.sum((1, 2)), np.full(320, 28))
            self.assertTrue(images[np.arange(len(labels)), labels+10].all())
            return original(images, labels)

        def draw(x, donor, uniforms):
            i = int(x[0].sum(1).argmax())
            self.assertTrue(x[:, i].all())
            self.assertEqual(int(donor[0].sum()), 9*32*784)
            rng = np.random.default_rng(146100+i)
            np.testing.assert_array_equal(uniforms, rng.integers(s.SCALE, size=(6, 28, 28)))
            batch = np.zeros((4, 6, 28, 28), np.uint8)
            for j in range(4):
                batch[j, :j+1, i+10] = 1
            return batch

        with patch.object(np, "load", side_effect=source), patch.object(
                judge146, "InkJudge", side_effect=reference), patch.object(
                s, "draw", side_effect=draw), patch.object(r, "_reference") as read:
            train, batches, hits, audit = r.replay(".", smoke=True)
        read.assert_not_called()
        self.assertFalse(audit["checked"])
        self.assertEqual(len(train), 10)
        self.assertEqual(set(batches), {8, 32})
        for size in batches:
            self.assertEqual(batches[size].shape, (10, 4, 6, 28, 28))
            self.assertEqual(hits[size].shape, (10, 4, 6))
            row = audit["by_size"][str(size)]
            self.assertEqual(row["digest"], sha256(batches[size].tobytes()).hexdigest())
            self.assertEqual(row["right"], dict(local=10, target=20, aligned=30, shuffled=40))
            self.assertEqual(row["gains"]["local"]["gained"], 20)
            self.assertEqual(row["gains"]["shuffled"]["lost"], 10)
        json.dumps(audit, allow_nan=False)

    def test_fail_closed_on_digest_animal_or_paired_drift(self):
        hits = np.random.default_rng(147).integers(2, size=(10, 4, 80)).astype(bool)
        row = draw146._score(hits.swapaxes(0, 1))
        row["digest"] = "abc"
        record = dict(row, each={name: draw146._score(a) for name, a in zip(s.ANIMALS, hits)})
        r._verify(record, row, hits, 32)
        for path in [("digest",), ("right", "aligned"), ("each", "rabbit", "right", "target"),
                     ("gains", "local", "lost"), ("gains", "shuffled", "gained"),
                     ("each", "cat", "gains", "target", "net")]:
            with self.subTest(path=path):
                changed = deepcopy(record)
                part = changed
                for key in path[:-1]:
                    part = part[key]
                part[path[-1]] = None
                with self.assertRaises(ValueError):
                    r._verify(changed, row, hits, 32)

    def test_full_requires_original_record(self):
        with patch.object(r, "SUMMARY") as path, patch.object(s, "load_split") as load:
            path.read_text.return_value = json.dumps({"revision": "different"})
            with self.assertRaisesRegex(ValueError, "source revision"):
                r.replay(".")
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
