"""Scalar and counterfactual checks for the transfer prior and continuation."""

from fractions import Fraction
from math import log2
from unittest.mock import patch
import unittest

import numpy as np

from binary import continue149, move149, strokes146 as s
from binary.translate149 import Model, METHODS


def blend(parent, fraction):
    prob = int(fraction*s.SCALE + Fraction(1, 2))
    return min(998000, max(2000, (int(parent)+prob+1)//2))


class TranslationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(23149)
        pages = (rng.random((16, 28, 28)) < .17).astype(np.uint8)
        cls.model = Model(pages[:8])
        cls.test = pages[8:]
        cls.codes = s.contexts(cls.test).reshape(8, 784)
        cls.pred, cls.gate, cls.count, cls.p = cls.model.forecast(cls.codes)

    def test_forecasts_against_fractions(self):
        m = self.model.remote
        self.assertTrue(self.gate.any())
        for key in self.pred:
            outside = ~self.gate
            np.testing.assert_array_equal(self.pred[key][outside], self.pred["local"][outside])
        for row, site in zip(*np.nonzero(self.gate)):
            idx = site, self.codes[row, site]
            n, k, g, h = (int(x[idx]) for x in (m.n, m.k, m.group_n, m.group_k))
            f = Fraction(h+1, g+2)
            priors = dict(coarse=f, exact=(k+4*f)/(n+4), plain=Fraction(k+1, n+2),
                          matched=(n*Fraction(h, g)+1)/(n+2), half=Fraction(1, 2))
            for key, prior in priors.items():
                self.assertEqual(self.pred[key][row, site], blend(self.p[row, site], prior))
        for row, codes in enumerate(self.codes):
            p, mask = self.model.step(np.arange(784), np.tile(codes, (3, 1)))
            for j, name in enumerate(METHODS):
                np.testing.assert_array_equal(mask[j], self.gate[row])
                np.testing.assert_array_equal(p[j], self.pred[name][row])

    def test_deletion_is_expected_loss_not_loss_of_average(self):
        y = self.test.reshape(8, 784)
        r = self.model.ablate(self.codes, y, self.pred, self.gate, self.p)
        m = self.model.remote
        results = []
        for a, b in zip(*np.nonzero(self.gate)):
            idx = b, self.codes[a, b]
            n, k, g, h = (int(x[idx]) for x in (m.n, m.k, m.group_n, m.group_k))
            diffs = []
            for obs in range(n):
                if n == 1:
                    after = int(self.pred["local"][a, b])
                else:
                    prior = (k-int(obs < k)+4*Fraction(h+1, g+2))/(n+3)
                    after = blend(self.p[a, b], prior)
                before = int(self.pred["exact"][a, b])
                if not y[a, b]:
                    before, after = s.SCALE-before, s.SCALE-after
                diffs.append(log2(before/after))
            results.append(sum(diffs)/n)
        self.assertGreater(r["gate_off"]["dots"], 0)
        self.assertGreater(r["retained"]["dots"], 0)
        self.assertAlmostEqual(r["all"]["bits_lost"], np.mean(results), places=12)

    def test_own_history_without_access_to_answers(self):
        row, pos = np.nonzero(self.gate & (np.arange(784) % 28 <= 21))
        row, pos = row[:40], pos[:40]
        self.assertEqual(len(row), 40)
        u = np.random.default_rng(217).integers(s.SCALE, size=(len(row), 7))
        out, active = continue149.generate(self.model, self.codes, row, pos, u)
        # Rebuild whole images after each step, erasing every future bit first.
        pages = np.tile(self.test[row].reshape(len(row), 784), (3, 1, 1))
        pages[:, np.arange(784) >= pos[:, None]] = 0
        for t in range(7):
            q = s.contexts(pages.reshape(-1, 28, 28)).reshape(pages.shape)
            p, gate = self.model.step(pos+t, q[:, np.arange(len(row)), pos+t])
            dots = (u[:, t] < p).astype(np.uint8)
            np.testing.assert_array_equal(out[:, :, t], dots)
            np.testing.assert_array_equal(active[:, t], gate.sum(1))
            pages[:, np.arange(len(row)), pos+t] = dots
        with self.assertRaises(ValueError):
            continue149.generate(self.model, self.codes, row, np.full_like(pos, 27), u)

    def test_empty_case_and_gate(self):
        ed = np.zeros_like(self.gate)
        report = continue149.measure(self.model, self.codes, self.test.reshape(8, 784), ed, 10)
        self.assertEqual(report["starts"], 0)
        self.assertIsNone(continue149.summarize({"a": report})["later_gains"]["local"]["error_reduction"])
        with self.assertRaisesRegex(ValueError, "ineligible"):
            continue149.generate(self.model, self.codes, np.array([0]), np.array([0]), np.zeros((1, 7)))

    def test_fresh_ranges_and_threshold(self):
        for smoke, lo, hi in ((False, 77892, 78148), (True, 1384, 1400)):
            x = np.full((hi, 784), 99, np.uint8)
            x[:, :17] += ((np.arange(hi)[:, None] >> np.arange(17)) & 1).astype(np.uint8)
            with patch.object(np, "load", return_value=x):
                rows = list(move149.queries(".", smoke))
            self.assertEqual([v[0] for v in rows], s.ANIMALS)
            for i, (_, images) in enumerate(rows):
                actual = images.reshape(hi-lo, 784)
                indices = actual[:, :17] @ (1 << np.arange(17))
                np.testing.assert_array_equal(indices, np.random.default_rng(i).permutation(hi)[lo:hi])
                self.assertFalse(actual[:, 17:].any())
            with patch.object(np, "load", return_value=x[:-1]), self.assertRaises(ValueError):
                next(move149.queries(".", smoke))
