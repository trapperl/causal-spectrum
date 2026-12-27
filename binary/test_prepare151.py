"""Preparation checks with synthetic data and no downloads or GPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from binary import prepare151 as prep, session151


class PreparationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = np.random.default_rng(151).integers(256, size=(2168, 784), dtype=np.uint8)
        cls.raw[:, :2] = [99, 100]

    def test_sorted_fit_and_permuted_audit_banks(self):
        with patch.object(np, "load", return_value=self.raw):
            train, ordered, human, unused = prep.datasets(Path("."), prep.settings(True))
        for i in range(10):
            r = np.random.default_rng(i).permutation(len(self.raw))
            for bank, ids in ((train, r[1400:1912]), (ordered, np.sort(r[1400:1912])),
                              (human, r[1000:1003]), (unused, r[1912:2168])):
                self.assertEqual(bank.dtype, np.uint8)
                np.testing.assert_array_equal(bank[i], self.raw[ids].reshape(-1, 28, 28) >= 100)

    def test_refuses_short_malformed_or_overlapping_sources(self):
        for raw in (self.raw[:-1], self.raw[:, :-1], self.raw.astype(np.int16)):
            with patch.object(np, "load", return_value=raw), self.assertRaises(ValueError):
                prep.datasets(Path("."), prep.settings(True))
        for change in (dict(judge=[1040, 1401]), dict(human=[1000, 1002]),
                       dict(unused=[1912, 2167]), dict(human=[1045, 1048])):
            with patch.object(np, "load", side_effect=AssertionError), self.assertRaises(ValueError):
                prep.datasets(Path("."), dict(prep.settings(True), **change))

    def test_smoke_through_audit_and_private_session(self):
        def draw(ordered, config):
            self.assertEqual(config["seed"], 151501)
            return (np.stack([ordered[:, i:i+8] for i in (0, 8, 16)]),
                    dict(local_replay=True, zero_mix_replay=True, first_band_match=True,
                         torch="fixture", peak_cuda_bytes=0))
        with TemporaryDirectory() as tmp, patch.object(prep, "fit_and_draw", draw), \
                patch.object(np, "load", return_value=self.raw.reshape(-1, 28, 28)):
            dest = Path(tmp)/"test"
            receipt = prep.run(Path(tmp), dest, smoke=True)
            self.assertEqual(receipt, json.loads((dest/"ready.json").read_text()))
            self.assertEqual(receipt["cards"], 100)
            self.assertFalse(set(receipt) & {"id", "labels", "predictions", "features", "checks",
                                             "image_digest", "scores", "rating", "automatic"})
            self.assertEqual(session151.Session(dest).state()["completed"], 0)
            with self.assertRaises(ValueError):
                session151.score(dest)
            self.assertFalse((dest/"summary.json").exists())
            with self.assertRaises(FileExistsError):
                prep.run(Path(tmp), dest, smoke=True)
