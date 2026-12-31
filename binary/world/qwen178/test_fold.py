"""Numerical reference checks for the 178 dictionary, corrections and physical slices."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ..qwen177.engine import Model
from ..qwen177.source import CONFIG, TENSOR_BYTES
from ..qwen177.structure import Plan
from ..qwen177.test_engine import Tiny, small
from .fold import Builder, FoldPlan, fit, projector, representatives, schedule


class DictionaryTests(unittest.TestCase):
    def test_representatives_match_dense_walk(self):
        # Include an inactive channel and empty positive and negative contexts.
        x = np.array([[1., 2., -1., 0., 3., 2.], [0., -2., 2., 0., 2., -2.],
                      [-3., 1., 2., 0., -2., 1.], [0., 0., 0., 0., 0., 0.]])
        removed = np.array([4, 0])
        survivors = np.array([5, 3, 2, 1])
        energy = np.array([9., 1., 2., 0., 1., 1.])
        m = np.hstack((np.maximum(x.T, 0), np.maximum(-x.T, 0)))
        dr, dc = np.diag(m.sum(1)), np.diag(m.sum(0))
        w = np.linalg.pinv(dr) @ m @ np.linalg.pinv(dc) @ m.T
        scores = np.sqrt(energy[removed]) @ w[removed]
        target = sorted(survivors, key=lambda j: (-scores[j], -energy[j], j))
        for count in (1, 2, 3, 4, 7):
            actual = representatives(x, removed, survivors, energy, count)
            np.testing.assert_array_equal(actual, target[:count])

    def test_projector_against_augmented_least_squares(self):
        rng = np.random.default_rng(178)
        x = rng.normal(size=(31, 9)) * np.arange(1, 10)
        ids = np.array([4, 8, 2, 6])
        z = x[:, ids]
        targets = rng.normal(size=(len(x), 7))
        for ridge in (0., .01, 1.2):
            penalty = np.diag(np.linalg.norm(z, axis=0) * np.sqrt(ridge))
            augmented = np.vstack((z, penalty))
            labels = np.vstack((targets, np.zeros((len(ids), targets.shape[1]))))
            expected = np.linalg.lstsq(augmented, labels, rcond=None)[0]
            actual = projector(x, ids, ridge) @ targets
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    def test_exact_nested_elimination(self):
        rng = np.random.default_rng(178)
        a, b = rng.integers(-4, 5, size=(2, 19))
        # Duplicate a, signed mixture and scaled b. Retained columns span all three.
        x = np.column_stack((a, b, 3*a - b, a, -2*b)).astype(np.float32)
        weight = rng.integers(-3, 4, size=(7, 5)).astype(np.float32)
        original = weight.copy()
        order = np.array([0, 2, 4, 3, 1])
        bank = fit(x, weight, np.ones(5), order, [3, 1, 2, 3], ridge=0)
        ids = bank["anchors"]
        self.assertEqual(set(ids), {1, 3})
        for k in (1, 2, 3):
            w = weight.copy()
            w[:, ids] = bank[str(k)]
            survivors = order[k:]
            np.testing.assert_allclose(x[:, survivors] @ w[:, survivors].T,
                                       x @ original.T, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(weight, original)

    def test_exact_proportional_units_have_no_ridge_bias(self):
        a = np.arange(-5, 6).astype(np.float32)
        x = np.column_stack([-2*a, a, a*a])
        w = np.array([[4., 1., 2.], [1., 2., 3.]], np.float32)
        bank = fit(x, w, np.ones(3), np.arange(3), [1])
        h = np.array([-4., .5, 12.])
        new = np.column_stack([-2*h, h, h*h])
        np.testing.assert_array_equal(new[:, bank["anchors"]] @ bank["1"].T, new @ w.T)
        self.assertGreater(np.abs(new[:, 1:] @ w[:, 1:].T - new @ w.T).max(), 1)

    def test_singular_dictionary_and_bad_inputs(self):
        x = np.ones((6, 4))
        x[:, 2] = 0
        w = np.eye(4)
        order = np.arange(4)
        for ridge in (0., .01):
            p = projector(x, order, ridge)
            self.assertTrue(np.isfinite(p).all())
            np.testing.assert_array_equal(p[2], 0)
        for edits, cuts in ((order, []), (order, [4]), (order, [0]),
                             (np.array([1, 1, 2, 3]), [1])):
            with self.assertRaises(ValueError):
                fit(x, w, np.ones(4), edits, cuts)
        for acts, energy, ridge in ((x[:0], np.ones(4), .01), (x, -np.ones(4), .01),
                                    (x, np.ones(4), np.nan), (x, np.ones(4), -.01)):
            with self.assertRaises(ValueError):
                fit(acts, w, energy, order, [1], ridge=ridge)
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit(x, w, np.ones(4), order, [1])

    def test_qwen_schedule(self):
        steps = schedule(CONFIG)
        self.assertEqual(len(steps), 32)
        self.assertEqual(steps[0], (1, 1))
        self.assertTrue(all(n <= m and a <= b for (n, a), (m, b) in zip(steps, steps[1:])))
        index = {"files": [None] * 64}
        sizes = [FoldPlan(CONFIG, ".", index, n, k).nbytes for n, k in steps]
        self.assertEqual(sizes, [TENSOR_BYTES - 30720*n*k for n, k in steps])
        self.assertTrue(all(a > b for a, b in zip(sizes, sizes[1:])))
        self.assertEqual(sizes[-1], 18_212_497_408)


class PhysicalFoldTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = small()
        self.src = Tiny(self.cfg)
        self.original = {k: w.copy() for k, w in self.src.w.items()}
        self.ids = np.random.default_rng(178).integers(self.cfg["vocab_size"], size=(5, 9))
        self.steps = [(1, 1), (2, 4), (3, 8)]
        self.full = Plan(self.cfg)
        self.index = self.build(self.root, self.ids)

    def build(self, directory, ids):
        reserve = []
        observer = Builder(self.cfg, 3, directory, reserve.append, steps=self.steps)
        logits, = Model(self.src, self.full, None).forecasts([ids], 0, 9, observer)
        self.assertTrue(np.isfinite(logits).all())
        self.assertEqual(len(reserve), len(self.full.layers))
        for i, n in enumerate(reserve):
            self.assertLess((directory / f"{i}.npz").stat().st_size, n)
        return observer.finish()

    def test_full_width_diagnostics_equal_physical_edits(self):
        cases = [("mlp", n, k) for n, k in self.steps] + [("single", 0, 0), ("head", 0, 0), ("kv", 0, 0)]
        for kind, suffix, cut in cases:
            with self.subTest(kind=kind, suffix=suffix, cut=cut):
                scores = {}
                for mode in ("mask", "delete", "wide_fold", "fold"):
                    p = FoldPlan(self.cfg, self.root, self.index, suffix, cut, kind, mode)
                    model = Model(self.src, p, None)
                    physical = sum(2*w.size for _, part in model.parts() for w in part.values())
                    self.assertEqual(p.nbytes, physical)
                    if mode in ("mask", "wide_fold"):
                        self.assertEqual(physical, self.full.nbytes)
                    else:
                        self.assertLess(physical, self.full.nbytes)
                    scores[mode] = model.predict(self.ids, 0, 9)
                for wide, narrow in (("mask", "delete"), ("wide_fold", "fold")):
                    np.testing.assert_allclose(scores[wide], scores[narrow], atol=3e-6, rtol=0)
                self.assertGreater(abs(scores["fold"] - scores["delete"]).max(), 1e-6)
        for key, saved in self.original.items():
            np.testing.assert_array_equal(self.src.w[key], saved)

    def test_ignore_confirmation_and_detect_changed_bank(self):
        ids = self.ids.copy()
        ids[3:] = (ids[3:] + 1) % self.cfg["vocab_size"]
        other = self.root / "other"
        other.mkdir()
        self.assertEqual(self.build(other, ids), self.index)
        # Appending leaves a loadable archive but invalidates the bank digest.
        with (self.root / "2.npz").open("ab") as f:
            f.write(b"changed")
        plan = FoldPlan(self.cfg, self.root, self.index, 1, 1)
        with self.assertRaisesRegex(ValueError, "changed fold bank"):
            Model(self.src, plan, None).predict(self.ids)
