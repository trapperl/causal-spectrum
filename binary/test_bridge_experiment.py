"""Independent checks of held-out inputs, validation, selection and aggregation."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import bridge_experiment as study
import bridge_fit
import world_model as wm


class CandidateTests(unittest.TestCase):
    def test_offline_cross_validation_against_explicit_folds(self):
        w = study.draw(1298600, 3)
        x, y = w['training'], w['observed']
        result, _ = bridge_fit.select(x, y)
        self.assertEqual(result['comparisons'], 3*9600)
        errors = np.zeros((6, 3, 4, 4), dtype=int)
        for f in range(4):
            outside = np.arange(64)//16 != f
            for j, name in enumerate(bridge_fit.NAMES):
                model = wm.fit(x[..., outside], y[..., outside], int(name[1]), int(name[3]))
                pred = wm.predict(model, x[..., ~outside])
                diff = pred ^ y[..., ~outside]
                for bit in range(4):
                    errors[j, :, :, bit] += ((diff >> bit) & 1).sum(axis=-1)
        np.testing.assert_array_equal(result['errors'], errors)
        np.testing.assert_array_equal(result['choice'], errors.argmin(axis=0))
        pooled = errors.sum(axis=(2, 3)).argmin(axis=0)
        np.testing.assert_array_equal(result['pooled'], pooled)
        all_x = np.broadcast_to(np.arange(256), (3, 4, 256))
        for name in bridge_fit.NAMES:
            full = wm.fit(x, y, int(name[1]), int(name[3]))
            np.testing.assert_array_equal(wm.predict(full, all_x), result['tables'][name])
        for i, j in enumerate(pooled):
            np.testing.assert_array_equal(result['tables']['pooled'][i],
                                          result['tables'][bridge_fit.NAMES[j]][i])

    def test_ties_and_invalid_budgets(self):
        x = np.zeros((2, 4, 8), np.int64)
        r, _ = bridge_fit.select(x, x)
        self.assertFalse(r['choice'].any())
        self.assertFalse(r['model']['weights'][..., 1:].any())
        for bad in [x[0], x[..., :0], x[..., :6], x[..., :7], x+300]:
            with self.assertRaises(ValueError):
                bridge_fit.select(bad, bad)

    def test_sensor_and_context_split(self):
        w = study.draw(1298601, 8)
        for train, test, held in zip(w['training'], w['query'], w['reserved']):
            self.assertEqual(len(set(held >> 4)), 4)
            for a, b in zip(train, test):
                self.assertEqual(len(set(a) | set(b) | set(held)), 64+48+64)
                self.assertFalse(set(a >> 4) & set(held >> 4))
        y = np.take_along_axis(w['truth'], w['training'], axis=2)
        self.assertFalse(np.array_equal(y, w['observed']))
        for i, k in enumerate((1, 2, 2, 3, 3)):
            bits = (w['truth'] ^ (np.arange(256) & 15))[:, :, None, :]
            response = (bits >> np.arange(4)[:, None]) & 1
            subset = response[w['family'] == i]
            self.assertTrue(len(subset))
            deps = np.stack([(subset != subset[:, np.arange(256) ^ (1 << p)]).any(axis=-1)
                             for p in range(8)], axis=-1)
            self.assertTrue((deps.sum(axis=-1) == k).all())

    def test_blind_to_ground_truth_and_rule_names(self):
        w = study.draw(1298602, 3)
        a, m, tables, _ = study.core(1298602, w)
        w['truth'] ^= 15
        w['family'][:] = 0
        b, other, forecasts, _ = study.core(1298602, w)
        self.assertEqual(m, other)
        np.testing.assert_array_equal(tables, forecasts)
        self.assertNotEqual(a['scores'], b['scores'])
        for k in ('forecasts', 'validation', 'choices', 'parameters'):
            self.assertEqual(a['signatures'][k], b['signatures'][k])
        single = wm.loads(json.dumps(m))
        np.testing.assert_array_equal(wm.predict(single, np.broadcast_to(np.arange(256),
                                                                       (1, 4, 256))), tables[:1])

    def test_integer_smoke_reference(self):
        r, *_ = study.core(1299800, study.draw(1299800, 4))
        path = Path(__file__).with_name('bridge-results')/'cpu.json'
        self.assertEqual(json.loads(path.read_text()),
                         dict(digest=study.fingerprint(r), comparisons=38400))

    def test_cuda_candidate_and_core_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        w = study.draw(1298603, 4)
        cpu = study.core(1298603, w)
        gpu = study.core(1298603, w, torch, True)
        self.assertEqual(cpu[0], gpu[0])
        self.assertEqual(cpu[1], gpu[1])
        np.testing.assert_array_equal(cpu[2], gpu[2])

    def test_all_scores_paired_and_recomputed(self):
        import bridge_jepa
        def fake(base, train, labels, query, tables, steps, guard, export=None):
            predictions = {g: {m: query & 15 for m in study.HEADS} for g in study.VISION}
            info = dict(decoder={g: dict(correct=0, total=query.size) for g in study.VISION})
            return predictions, info, dict(jepa=0., heads=0.)
        progress, gains = study.blank(), []
        for seed in (1298604, 1298605):
            with patch.object(bridge_jepa, 'run', side_effect=fake):
                r, _ = study.block(seed, 3, 2)
            study.accumulate(progress, json.loads(json.dumps(r)))
            self.assertEqual(len(r['scores']), len(study.COLUMNS))
            a = r['core']['totals']['reserved']
            gains.append((a['adaptive']['correct']-a['d3k4']['correct'])/a['adaptive']['n'])
        s = study.summarize(progress)
        self.assertEqual(s['digest'], study.fingerprint(s['block_digests']))
        g = s['paired']['reserved/adaptive-d3k4']
        self.assertAlmostEqual(g['gain'], np.mean(gains))
        self.assertAlmostEqual(g['se'], abs(gains[0]-gains[1])/2)
        self.assertEqual(np.sum(s['selection']['counts']), 96)
        json.dumps(s, allow_nan=False)
        r['scores'][0] += 1
        with self.assertRaises(ValueError):
            study.accumulate(progress, r)


if __name__ == '__main__':
    unittest.main()
