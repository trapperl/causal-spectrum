"""026. Data isolation, action accuracy, decision counts and GPU parity."""
import unittest
from unittest.mock import patch

import numpy as np

import archive_experiment as ex


BASE = 2786500


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tape = {}
        cls.record, _ = ex.block('026', BASE, 32, trace=cls.tape)
        cls.store = ex.memory.Archive.restore(cls.record['model'])

    def test_one_probe_has_no_future(self):
        panel = ex._panel(BASE, 32)
        readings = panel[1]
        a, b = ex._measure(self.store, readings)
        other = readings.copy()
        other[:, 1] = 0.
        changed, _ = ex._measure(self.store, other)
        for k in a:
            np.testing.assert_array_equal(a[k], changed[k])
        np.testing.assert_array_equal(a['candidate'], b['candidate'])
        self.assertEqual(self.store.export(), self.record['model'])

    def test_labels_and_target_cannot_change_forecasts(self):
        panel = ex._panel(BASE, 32)
        w, readings, path, goal = panel
        altered = dict(w, family=w['family'][::-1], kind=w['kind'][::-1])
        trace = {}
        with patch.object(ex, '_panel', return_value=(altered, readings, path, -goal)):
            record, _ = ex.block('026', BASE, 32, trace=trace)
        self.assertEqual(record['model'], self.record['model'])
        self.assertEqual(trace['events'], self.tape['events'])
        for a, b in zip(self.tape['tests'], trace['tests']):
            for k in ('candidate', 'accepted', 'second', 'prediction', 'hits'):
                self.assertEqual(a[k], b[k])
        self.assertEqual(self.record['totals']['first_all'], record['totals']['first_all'])

    def test_path_is_reserved_and_shared(self):
        _, _, path, _ = ex._panel(BASE, 32)
        for row in path:
            self.assertEqual(len(set(row)), 64)
            for choice in ex.memory.TRIALS:
                self.assertNotIn(choice, row)
                self.assertNotIn(624-choice, row)

    def test_replay_actions_and_rates(self):
        t = self.record['totals']
        self.assertEqual(len(self.tape['events']), 32)
        self.assertEqual(len(self.tape['tests']), 32)
        for s in ex.scene.KINDS:
            rows = [e for e in self.tape['tests'] if e['kind'] == s]
            self.assertEqual(len(rows), 8)
            for e in rows:
                z = pos = 0.
                for u in e['actions']:
                    z = (z+u)/2
                    pos += np.sign(z)*e['truth'][int(abs(z)*32)]
                self.assertAlmostEqual(pos, e['actual'], places=12)
                self.assertEqual(e['hits']['gate'], e['hits']['forced' if e['accepted'] else 'active'])
            for k, tol in [('goal', .1), ('precise', .025)]:
                self.assertEqual(t[k+'_'+s]['gate']['correct'],
                                 sum(abs(e['actual']-e['target']) <= tol for e in rows))
            c = t['decision_'+s]
            self.assertEqual(sum(r['correct'] for r in c.values()), 8)
            self.assertEqual(c['both']['correct'], sum(e['accepted'] and e['second'] for e in rows))
            for a in ex.ARMS:
                self.assertEqual(t['first_'+s][a]['correct'], sum(e['hits'][a] for e in rows))
                self.assertEqual(t['first_'+s][a]['n'], 8*64)
            harm = sum(e['hits']['active']-e['hits']['gate'] >= 7 for e in rows)
            self.assertEqual(t['harm1_'+s]['gate']['correct'], harm)

    def test_bad_size_and_early_stop(self):
        with self.assertRaises(ValueError):
            ex.block('026', BASE, 24)
        with self.assertRaises(ValueError):
            ex.block('025', BASE, 16)
        def stop():
            raise TimeoutError
        with self.assertRaises(TimeoutError):
            ex.block('026', BASE, 16, guard=stop)

    def test_cuda_plans(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        cpu, _ = ex.block('026', BASE, 16)
        gpu, _ = ex.block('026', BASE, 16, torch, True)
        self.assertEqual(cpu['comparisons'], 110000)
        self.assertEqual(cpu, gpu)


if __name__ == '__main__':
    unittest.main()
