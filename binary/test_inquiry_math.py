"""Discovery and held-out scoring on development seeds only."""
import json
import unittest
from unittest.mock import patch
import numpy as np

import glide_model as gm
import inquiry_experiment as ex
import inquiry_math as laws
import inquiry_refine as refine
import inquiry_scene as scene


class SymbolicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = scene.world(2097400, 16)
        cls.data = scene.discovery(cls.w, 256)
        # A fit must work with only the recorded movie and commands.
        with patch.object(scene, 'step', side_effect=AssertionError), \
             patch.object(scene, 'world', side_effect=AssertionError):
            cls.m = laws.fit(*cls.data, dense=True)
            cls.rich = refine.fit(cls.m, *cls.data)

    def test_grammar(self):
        self.assertEqual(len(set(map(tuple, laws.TERMS))), 536)
        self.assertEqual(laws.describe((1, -2, 1, 2, 1)), 'cos(X-2Y) * vy * ax')
        self.assertFalse(any(np.array_equal(c, [1, 0, 1, 0, 0]) for c in laws.TERMS))
        self.assertTrue(np.max(abs(laws.TERMS[:, :2]).sum(1)) == 5)

    def test_decode_and_refinement(self):
        m = self.m
        score = ex._structure(self.w, m, self.rich, {}, None)
        self.assertGreaterEqual(score['exact']['correct'], 9)
        self.assertGreaterEqual(score['coefficient']['correct'], 9)
        self.assertEqual(score['clean']['correct'], 2)
        self.assertGreaterEqual(score['refined']['correct'], 1)
        self.assertEqual(score['spurious']['correct'], 0)

    def test_vectorized_sparse_basis_and_export(self):
        rng = np.random.default_rng(42)
        p = rng.uniform(0., 32., (16, 2, 3, 2))
        v = rng.normal(size=p.shape)
        a = rng.integers(5, size=p.shape[:-1])
        x, y = laws.move(self.m, p, v, a)
        z = gm._inputs(p, v, a)
        for i in range(len(p)):
            design = laws._selected(z[i].reshape(-1, 9), self.m['code'][i])
            np.testing.assert_allclose(y[i].reshape(-1, 2),
                (design @ self.m['weights'][i]).clip(-6., 6.), atol=1e-12)
            single = laws.load(json.loads(json.dumps(laws.export(self.m, i))))
            xx, yy = laws.move(single, p[i:i+1], v[i:i+1], a[i:i+1])
            np.testing.assert_allclose((xx[0], yy[0]), (x[i], y[i]), atol=1e-12)
        item = laws.export(self.m)
        item['code'][0][0] = 8
        with self.assertRaises(ValueError):
            laws.load(item)

    def test_heldout_panel_and_trace(self):
        trace = {}
        models = dict.fromkeys(ex.ARMS['021'], self.m)
        totals, hits = ex._forecasts(self.w, models, self.rich, lambda: None)
        ex._structure(self.w, self.m, self.rich, hits, trace)
        self.assertEqual(len(json.loads(json.dumps(trace))['equations']), 16)
        for arm in models:
            self.assertEqual(totals['forecast8'][arm]['correct'], sum(hits[arm]))
            self.assertEqual(totals['supported'][arm]['n'], 12*16)
        self.assertGreater(totals['supported']['symbolic']['correct'],
                           totals['supported']['old']['correct'])

    def test_reuse_structure_only(self):
        target = scene.world(2097600, 16, related=self.w)
        np.testing.assert_array_equal(self.w['code'], target['code'])
        self.assertFalse(np.array_equal(self.w['coeff'], target['coeff']))
        data = scene.discovery(target, 28)
        with patch.object(laws, '_search', side_effect=AssertionError):
            fitted = laws.fit(*data, support=self.m['code'])
        np.testing.assert_array_equal(fitted['code'], self.m['code'])
        self.assertFalse(np.array_equal(fitted['weights'], self.m['weights']))
        self.assertFalse(np.array_equal(fitted['detector']['background'],
                                        self.m['detector']['background']))


if __name__ == '__main__':
    unittest.main()
