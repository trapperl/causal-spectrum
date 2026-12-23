"""Independent checks of the 010 simulator, information boundaries and scoring."""
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

import world_experiment as e
import world_model


class WorldExperimentTests(unittest.TestCase):
    def test_context_split_and_change(self):
        w = e.draw(1198200, 5)
        combined = np.concatenate((w['train'], w['audit'],
                                   np.broadcast_to(w['reserved'][:, None], (5, 4, 64))), axis=2)
        np.testing.assert_array_equal(np.sort(combined, axis=2),
                                      np.broadcast_to(np.arange(256), combined.shape))
        for row in w['reserved']:
            self.assertEqual(len(set(row >> 4)), 4)
        delta = w['truth'] ^ w['shifted']
        for i, key in enumerate(w['changed']):
            self.assertEqual(np.count_nonzero(delta[i]), 256)
            self.assertTrue((delta[i, key//4] == 1 << (key % 4)).all())
        for k, a in e.draw(1198200, 1).items():
            np.testing.assert_array_equal(a[0], w[k][0], err_msg=k)

    def test_balanced_mechanisms_by_boolean_derivatives(self):
        w = e.draw(1198201, 2)
        x = np.arange(256)
        for group in ('truth', 'higher'):
            for truth in w[group]:
                counts = []
                for button in range(4):
                    for lamp in range(4):
                        f = ((truth[button] ^ x) >> lamp) & 1
                        depends = sum((f != f[x ^ (1 << j)]).any() for j in range(8))
                        counts.append((int(depends), min(int(f.sum()), int(256-f.sum()))))
                target = ([(3, 128)]*16 if group == 'higher' else
                          [(1, 128)]*4 + [(2, 128)]*4 + [(2, 64)]*8)
                self.assertCountEqual(counts, target)

    def test_nearest_transfers_toggle_and_breaks_ties_by_observation_order(self):
        train = np.array([[[2, 1, 31]]])
        next_states = np.array([[[6, 9, 0]]])
        query = np.array([[[0, 3, 31, 15]]])
        np.testing.assert_array_equal(e.nearest(train, next_states, query), [[[4, 7, 0, 0]]])

    def test_margin_accepts_by_weakest_bit_and_stable_ties(self):
        truth = np.array([[[1, 1, 1, 1]]])
        pred = np.array([[[1, 0, 1, 0]]])
        margins = np.full((1, 1, 4, 4), 100)
        margins[0, 0, 1] = [8, 1, 9, 8]
        counts = e.selective(truth, pred, margins)
        self.assertEqual(counts['all']['wrong'], 2)
        self.assertEqual(counts['all']['bit_correct'], 14)
        self.assertEqual(counts['margin']['answered'], 2)
        self.assertEqual(counts['margin']['wrong'], 0)

    def test_autonomous_rollout_does_not_receive_true_intermediate_lamps(self):
        # Every press increments the state. One bad transition traps the
        # autonomous predictor at zero. A true step-7 state frees the teacher.
        truth = np.broadcast_to((np.arange(256)+1) % 16, (1, 4, 256))
        pred = truth.copy()
        pred[:, :, 240] = 0
        result = e.rollout(truth, pred, np.array([[240]]), 1198202)
        for t in e.HORIZONS:
            self.assertEqual(result[f'step{t}']['wrong'], 1)
        self.assertEqual(result['teacher8']['correct'], 1)

    def test_ordered_pairs_and_infeasible_goals(self):
        w = e.draw(1198203, 2)
        start, table = w['reserved'], w['truth']
        first, pairs = e._pairs(table, start)
        for i, x in enumerate(start[0]):
            for a in range(4):
                lamps = table[0, a, x]
                self.assertEqual(first[0, i, a], lamps)
                for b in range(4):
                    self.assertEqual(pairs[0, i, a*4+b], table[0, b, (x & 240) | lamps])
        results = e.planning(table, table, start, 1198203)
        self.assertEqual(results['learned']['wrong'], 0)
        self.assertGreater(results['learned']['correct'], 0)
        self.assertEqual(results['blind']['answered'], results['learned']['answered'])
        constant = np.zeros_like(table)
        for t in e.planning(constant, constant, start, 1198203).values():
            self.assertEqual(t['answered'], 0)
            self.assertIsNone(e.rates(t)['exact'])

    def test_holdout_labels_cannot_change_parameters_or_predictions(self):
        base, n = 1198204, 3
        a, _ = e.block(base, n)
        panel = e.draw(base, n)
        saved = world_model.loads(json.dumps(a['model']))
        x = panel['train'][:1, :, :64]
        y = np.take_along_axis(panel['truth'][:1], x, axis=2)
        recovered = world_model.fit(x, y)
        for k in ('masks', 'weights'):
            np.testing.assert_array_equal(saved[k], recovered[k])
        for source in ('truth', 'higher', 'shifted'):
            table = panel[source]
            audit = panel['audit']
            np.put_along_axis(table, audit, np.take_along_axis(table, audit, axis=2) ^ 15, axis=2)
            table[np.arange(n)[:, None, None], np.arange(4)[None, :, None],
                  panel['reserved'][:, None, :]] ^= 15
        with patch('world_experiment.draw', return_value=panel):
            b, _ = e.block(base, n)
        self.assertEqual(a['model'], b['model'])
        self.assertNotEqual(a['scores'], b['scores'])
        for k in a['signatures']:
            if k != 'panel':
                self.assertEqual(a['signatures'][k], b['signatures'][k], k)

    def test_block_replay_costs_and_paired_uncertainty(self):
        progress, deltas = e.blank(), []
        for base in (1198205, 1198206):
            r, times = e.block(base, 4)
            self.assertEqual(r['comparisons'], 4*68224)
            self.assertEqual(len(times), 2*e.FITS+3)
            for t in e.BUDGETS:
                self.assertGreaterEqual(times[f'fit_{t}'], 0.)
                self.assertGreaterEqual(times[f'inference_{t}'], 0.)
                self.assertEqual(r['totals']['curve'][f't{t}']['queries'], 4*4*t)
            self.assertEqual(r, e.block(base, 4)[0])
            self.assertEqual(len(r['scores']), len(e.COLUMNS))
            for col, score in zip(e.COLUMNS, r['scores']):
                g, m, k = col.split('/')
                self.assertIs(type(score), int)
                self.assertEqual(score, r['totals'][g][m][k])
            for group, methods in e.METHODS.items():
                self.assertCountEqual(r['totals'][group], methods)
                for t in r['totals'][group].values():
                    self.assertEqual(t['wrong']+t['correct'], t['answered'])
                    self.assertEqual(t['bit_correct']+t['bit_wrong'], t['bits'])
            p = r['totals']['uncertainty_noisy']
            deltas.append(p['margin']['correct']/p['margin']['answered'] -
                          p['all']['correct']/p['all']['answered'])
            e.accumulate(progress, json.loads(json.dumps(r)))
        s = e.summarize(progress)
        self.assertEqual(s['digest'], e.fingerprint(s['block_digests']))
        pair = s['paired']['uncertainty_noisy/margin-random']['correct']
        self.assertAlmostEqual(pair['gain'], sum(deltas)/2)
        self.assertAlmostEqual(pair['se'], abs(deltas[0]-deltas[1])/2)
        self.assertEqual(s['rates']['change']['updated']['queries_per_world'], 512)
        self.assertEqual(s['rates']['change']['frozen']['queries_per_world'], 256)
        self.assertEqual(s['paired']['alarm/attached-host']['correct'],
                         s['paired']['alarm/attached-host']['bit_correct'])
        json.dumps(s, allow_nan=False)

    def test_host_readout_and_mismatched_model(self):
        w = e.draw(1198209, 2)
        x, q = w['train'], w['audit']
        y = e._at(w['truth'], x)
        m = world_model.fit(x[:, :, :64], y[:, :, :64])
        out, signal = e.alarm(m, x[:, :, 64:], y[:, :, 64:], q, 1198209)
        self.assertFalse(np.array_equal(out['attached'], out['mismatched']))
        self.assertEqual(out['host'].shape, q.shape)
        # Rebuild a held-out decision with ordinary scalar dot products.
        z = np.concatenate((x[:, :, 64:], q), axis=-1)
        raw = np.concatenate((2*((z[..., None] >> np.arange(8)) & 1)-1,
                              np.ones_like(z[..., None])), axis=-1)
        labels = signal(y[:, :, 64:])[0, 0]
        for key, f in [('host', raw), ('attached', world_model.attach(m, z, raw))]:
            if key == 'attached':
                f[..., 9:13] = 2*f[..., 9:13]-1
            votes = [int(2*v-1)*np.dot(f[0, 0, i], f[0, 0, 64]) for i, v in enumerate(labels)]
            self.assertEqual(int(sum(votes) > 0), out[key][0, 0, 0])

    def test_guards_and_size(self):
        with self.assertRaises(ValueError):
            e.block(1198207, 0)
        with self.assertRaises(TimeoutError):
            e.block(1198207, 1, guard=Mock(side_effect=[None, None, TimeoutError()]))

    def test_cuda_exact_training_inference_and_rollouts(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch absent')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        self.assertEqual(e.block(1198208, 4, torch, verify=True)[0], e.block(1198208, 4)[0])


if __name__ == '__main__':
    unittest.main()
