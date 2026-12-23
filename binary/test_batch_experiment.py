"""Shared ranking, matched neural controls and directional-probe tests."""
import unittest

import numpy as np

import batch_arm as arm
import batch_direction as direction
import batch_host as host
import batch_experiment as ex


BASE = 2858000


class SharedTests(unittest.TestCase):
    def test_integer_oracle(self):
        x = np.array([[[1000., -1000.], [-.5, 2.5]], [[.5, .25], [1., -2.]]])
        y = np.array([[-1000., 1000.], [2.5/4096, 3.5/4096]])
        rank = ex.Ranker()
        expected = [[sum((round(a*4096)-round(b*4096))**2 for a, b in zip(row, target))
                     for row in rows] for rows, target in zip(x, y)]
        np.testing.assert_array_equal(rank(x, y), expected)
        self.assertEqual(rank.count, 4)
        for invalid in (np.full_like(x, np.nan), x[:, :, :1], x*2, x[0]):
            with self.assertRaises(ValueError):
                rank(invalid, y)

    def test_all_cpu_reference_counts(self):
        import batch_verify
        import json
        refs = json.loads(batch_verify.REFERENCE.read_text())
        self.assertEqual(set(refs), set(ex.STUDIES))
        for s in ex.STUDIES:
            self.assertGreater(ex.comparisons(s), 625)
            self.assertEqual(refs[s]['comparisons'], ex.comparisons(s)*16)
            self.assertEqual(len(ex.columns(s)), len(set(ex.columns(s))))
            def stop():
                raise TimeoutError
            with self.assertRaises(TimeoutError):
                ex.block(s, BASE, 16, guard=stop)

    def test_gpu_ranking(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        rng = np.random.default_rng(BASE)
        x = rng.uniform(-1000, 1000, (16, 625, 8))
        y = rng.uniform(-1000, 1000, (16, 8))
        np.testing.assert_array_equal(ex.Ranker(torch, True)(x, y), ex.Ranker()(x, y))

    def test_sensor_planes_and_frozen_predictor(self):
        plain, spectral, heads = host.rebuild(BASE, steps=1)
        obs, cmd, y = host._panel(BASE, 16, 8101, False)
        old = {k: x.copy() for k, x in spectral.params.items()}
        views = host.features(plain, spectral, obs, cmd)
        pred = host.predict(heads, views)
        self.assertEqual(set(pred), set(host.ARMS))
        np.testing.assert_allclose(views['attached'][:, :, -1], views['physics'].T)
        np.testing.assert_allclose(views['wrong'][:, :, -1], np.roll(views['physics'].T, 1, 1))
        np.testing.assert_array_equal(views['residual'], views['spectral'])
        for name in old:
            np.testing.assert_array_equal(old[name], spectral.params[name])
        y.fill(0)
        new = host.predict(heads, host.features(plain, spectral, obs, cmd))
        for name in pred:
            np.testing.assert_array_equal(pred[name], new[name])
            self.assertEqual(pred[name].shape, (16, 4))

    def test_residual_zero_head_is_direct_physics(self):
        x = np.random.default_rng(BASE).normal(size=(4, 18, 9))
        y = x[:, :, -1].T
        data = dict(physics=y, residual=x)
        fitted = host.fit_heads(data, y)
        result = host.predict(fitted, data)
        np.testing.assert_array_equal(result['residual'], y)

    def test_equal_effort_and_observational_alias(self):
        c, axis, _ = direction._cases(BASE, 32)
        np.testing.assert_array_equal(arm.simulate(c, np.zeros(36), np.zeros(2)), 0.)
        p = direction.PROBES
        self.assertEqual(len(p), len(np.unique(p, axis=0)))
        np.testing.assert_allclose((p*p).sum(1), 36*2.5**2)
        choices, ends, gram = direction.policy(c, axis, np.zeros(len(c), int))
        for i, j in enumerate(axis):
            spread = np.square(ends[i, 2*j+1]-ends[i, 2*j]).sum(1)
            self.assertEqual(choices['direction'][i], spread.argmax())
            np.testing.assert_allclose(gram[i, :, j, j], spread)
            self.assertGreaterEqual(np.linalg.eigvalsh(gram[i]).min(), -1e-8)

    def test_directional_pairs_and_lower_bound(self):
        trace = {}
        r, _ = ex.block('034', BASE, 32, trace=trace)
        c = r['totals']
        self.assertEqual(c['bound']['midpoint_identity'], dict(correct=1024, n=1024))
        self.assertTrue(all(v > 0 for v in trace['floor']))
        for key in c['identify']:
            self.assertEqual(c['load'][key]['correct']+c['drag'][key]['correct'],
                             c['identify'][key]['correct'])
        self.assertEqual(r['comparisons'], 633*32)


if __name__ == '__main__':
    unittest.main()
