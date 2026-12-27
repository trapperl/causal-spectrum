"""CPU reference tests for experiment 151. Inputs are synthetic."""

from fractions import Fraction
import importlib.util
import json
import unittest
from unittest.mock import patch

import numpy as np

from binary import styles151 as study


class NearestTest(unittest.TestCase):
    def test_distance_against_rational_oracle(self):
        rng = np.random.default_rng(151)
        counts = np.array([2, 3, 5, 7, 0, 11, 13, 0, 2, 4, 6, 3])
        start = np.array([3, 8, 0, 11])
        pages = rng.integers(2, size=(4, 28, 28), dtype=np.uint8)
        totals = np.stack([rng.integers(n+1, size=(28, 28)) for n in counts])
        prototypes = study._tiles(totals, 28)
        for end in (4, 16, 24):
            for shift in (False, True):
                actual = study._nearest(pages, end, start, counts, prototypes, 6, shift)
                for page, unit, chosen in zip(pages, start, actual, strict=True):
                    def dist(candidate):
                        total = Fraction(0)
                        for r in range(0, end, 4):
                            for c in range(0, 28, 4):
                                src = (c-12) % 28 if shift else c
                                observed = int(page[r:r+4, src:src+4].sum())
                                ink = int(totals[candidate, r:r+4, c:c+4].sum())
                                total += abs(observed-Fraction(ink, int(counts[candidate])))
                        return total
                    ids = [i for i, n in enumerate(counts)
                           if i//6 == unit//6 and i != unit and n]
                    np.testing.assert_array_equal(chosen, sorted(ids, key=dist)[:3])

    def test_ties_empty_styles_and_future(self):
        starts, counts = np.array([1, 4]), np.array([0, 3, 6, 2, 9, 1])
        totals = np.zeros((6, 28, 28), np.int64)
        totals[1:5, 0, 0] = 1
        totals[2, 0, 0] = 2
        totals[4, 0, 0] = 3
        pages = np.zeros((2, 28, 28), np.uint8)
        def choose():
            return study._nearest(pages, 4, starts, counts, study._tiles(totals, 28), 6)
        np.testing.assert_array_equal(choose(), [[5, 2, 4], [5, 1, 2]])
        pages[:, 4:] = 1
        totals[3, 4:] = 2
        np.testing.assert_array_equal(choose(), [[5, 2, 4], [5, 1, 2]])
        counts[2:4] = 0
        with self.assertRaisesRegex(ValueError, "four populated"):
            choose()
        counts[1] = 0
        with self.assertRaisesRegex(ValueError, "empty starting"):
            choose()

    def test_set_change_ignores_ranking(self):
        images = np.zeros((3, 2, 12, 12), np.uint8)
        images[1, 1, 4:6, 8] = 1
        slots = np.tile([1, 2, 3], (2, 3, 2, 1))
        slots[1, 0, 0] = [2, 3, 1]
        slots[1, 0, 1] = [3, 4, 5]
        d = study._diagnostics(images, slots)
        self.assertEqual(d["map"], dict(changed_drawings=1, changed_dots=2, selections=4,
                                        transitions=2, changed_selections=1, replaced_styles=2))
        self.assertEqual(d["misaligned"]["changed_selections"], 0)
        json.dumps(d, allow_nan=False)


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs the 151 PyTorch environment")
class TorchTest(unittest.TestCase):
    def setUp(self):
        import torch
        from binary.picture_memory import Memory
        self.torch = torch
        rng = np.random.default_rng(587)
        images = torch.tensor(rng.integers(2, size=(20, 12, 12)), dtype=torch.uint8)
        self.kinds = torch.arange(2).repeat_interleave(10)
        memory = Memory(2, 6, size=12, device="cpu")
        # Each animal has five populated and one empty style.
        with patch.object(memory, "sort_styles", return_value=torch.arange(5).repeat(4)):
            self.memory = memory.learn(images, self.kinds)

    def test_scalar_replay_of_mixture_and_sharpening(self):
        torch = self.torch
        from binary.picture_memory import NEAR
        memory, kinds = self.memory, self.kinds
        images, stats = study.draw(memory, kinds)
        self.assertTrue(stats["local_replay"] and stats["zero_mix_replay"])
        self.assertTrue(stats["first_band_match"])
        self.assertEqual(images.dtype, np.uint8)
        self.assertEqual(images.shape, (3, len(kinds), 12, 12))
        self.assertGreater(stats["map"]["changed_dots"], 0)
        np.testing.assert_array_equal(images[0], memory.draw(kinds, seed=151001, firm=1.4).numpy())
        g = torch.Generator(device="cpu").manual_seed(151001)
        unit = 6*kinds + torch.multinomial(memory.often.reshape(2, 6)[kinds].float(),
                                           1, generator=g)[:, 0]
        prototypes = study._tiles(memory.ink[0].reshape(-1, 12, 12).numpy(), 12)
        thresholds = torch.stack([torch.rand(len(kinds), generator=g) for _ in range(144)])
        for arm in (1, 2):
            # Generate a single trajectory from scratch, explicitly evaluating
            # each style on this trajectory's own dots at each location.
            i = 12
            page = np.zeros((12, 12), np.uint8)
            anchor = unit[i:i+1]
            for r in range(12):
                if r in (4, 8):
                    ids = study._nearest(page[None], r, anchor.numpy(), memory.often.numpy(),
                                         prototypes, 6, shift=arm == 2)
                    other = torch.tensor(ids[0])
                for c in range(12):
                    code = sum(int(page[r+y, c+x]) << k for k, (y, x) in enumerate(NEAR)
                               if r+y >= 0 and 0 <= c+x < 12)
                    place = 12*r+c
                    def chance(index):
                        return memory.chance(index, torch.tensor(place), torch.tensor(code))
                    p = chance(anchor)
                    if r >= 4:
                        p = .75*p + .25*chance(other).mean()
                    page[r, c] = int(thresholds[place, i] < torch.sigmoid(torch.logit(p)*1.4))
            np.testing.assert_array_equal(images[arm, i], page)

    def test_reference_drift_invalidates_run(self):
        wrong = self.torch.full((20, 12, 12), 2)
        with patch.object(self.memory, "draw", return_value=wrong):
            with self.assertRaisesRegex(RuntimeError, "replay mismatch"):
                study.draw(self.memory, self.kinds)
