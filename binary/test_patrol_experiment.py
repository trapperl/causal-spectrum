"""Test the investigator, clock, scoring and saved model without revealing event labels."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import glide_model as gm
import glide_scene as env
import glide_vision as vision
import patrol_experiment as ex
import patrol_model as control
import patrol_scene as scene
import patrol_verify as check


class PatrolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = 1597650
        cls.w = scene.world('016', cls.base, 4)
        cls.tape = {}
        cls.record, cls.times = ex.block('016', cls.base, 4, trace=cls.tape)
        cls.fit = ex.discover(cls.base, cls.w['old'], cls.w['bg'], {}, lambda: None)

    def test_scoring_and_shared_budget(self):
        self.assertEqual(len(ex.COLUMNS), len(set(ex.COLUMNS)))
        self.assertEqual(len(check.denominators(self.record)), len(ex.COLUMNS))
        self.assertEqual(self.record['comparisons'], 1_922_500)
        self.assertEqual(len(self.tape['rows']), 128)
        totals = self.record['totals']
        for arm in ex.ARMS:
            self.assertEqual(totals['occupancy'][arm]['n'], 512)
            self.assertEqual(totals['changed'][arm]['n'], 384)
            self.assertEqual(totals['stable'][arm]['n'], 128)
            self.assertEqual(totals['reached'][arm]['n'], 16)
            self.assertEqual(totals['late'][arm]['n'], 90)
            self.assertEqual(totals['last_three'][arm]['n'], 126)
            self.assertEqual(totals['alarm4'][arm]['n'], 15)
        self.assertEqual(totals['free']['clock']['correct'], 3*96)
        for arm in ('passive', 'frozen'):
            self.assertEqual(totals['free'][arm]['correct'], 384)
        self.assertEqual(totals['bank']['last_used']['n'], 9)
        self.assertEqual(totals['bank']['ever_learned']['n'], 3)

    def test_isolated_pixel_only_pilot_matches_the_full_batch(self):
        i = self.tape['index']
        w = self.w
        detector = vision.load(vision.export(self.fit['detector'], i))
        init = control.Fleet(detector, self.fit['weights'][i:i+1], w['warm'][i:i+1], ['memory'])
        start = json.loads(json.dumps(init.export(), allow_nan=False))
        pilot = control.Pilot(start, w['warm'][i], w['goal_images'][i, 0])
        state = w['start']
        for t, row in enumerate(self.tape['rows']):
            with patch.object(scene, 'motion', side_effect=AssertionError):
                if t % 32 == 0:
                    pilot.set_goal(w['goal_images'][i, t//32])
                a, probe = pilot.choose()
            self.assertEqual((a, probe), (row['action'][-1], row['probe'][-1]))
            state = env.step(scene.motion(w, t), *state, np.full(4, a))
            image = scene.render(w, t, state[0])[i, 0]
            result = pilot.update(a, image)
            self.assertEqual(result['alarm'], row['alarm'][-1])
            self.assertEqual(result['recalled'], row['recall'][-1])
            np.testing.assert_allclose(result['position'], row['estimate'][-1], atol=1e-6)
        check.model_difference(self.record['model'], pilot.export())

    def test_restored_bank_and_model(self):
        obj = self.record['model']
        i = self.tape['index']
        args = self.w['warm'][i], self.w['goal_images'][i, 0]
        pilot = control.Pilot(json.loads(json.dumps(obj, allow_nan=False)), *args)
        self.assertEqual(obj, pilot.export())
        self.assertIn(pilot.choose()[0], range(5))
        for fields in ({'label': 1}, {'moving': 2}, {'weights': np.zeros((5, 2))},
                       {'weights': np.full((9, 2), np.nan)}, {'bank': {}}):
            with self.assertRaises(ValueError):
                control.Pilot(dict(obj, **fields), *args)

    def test_starts_only_after_evidence_and_keeps_clock(self):
        f = control.Fleet(self.fit['detector'], self.fit['weights'], self.w['warm'],
                          ['memory', 'adaptive', 'full', 'passive'])
        with self.assertRaises(ValueError):
            f.choose()
        f.set_goal(self.w['goal_images'][:, :1])
        a, probe = f.choose()
        self.assertFalse(probe.any())
        expected, _ = gm.move(f.state['weights'], f.state['pos'], f.state['vel'], a)
        info = f.observe(a, (expected+1) % 32, np.ones(4, bool), np.zeros(4, bool))
        self.assertTrue(info['alarm'].all())
        self.assertEqual(f.age.tolist(), [0]*4)
        self.assertEqual(f.choose()[1].tolist(), [True, True, True, False])
        self.assertFalse(f.valid.any())
        # Missing images cannot become fitted motion or new memories.
        for _ in range(16):
            a, probe = f.choose()
            info = f.observe(a, np.zeros((4, 2)), np.zeros(4, bool), np.zeros(4, bool))
            self.assertFalse((info['saved'] >= 0).any())
            self.assertFalse((info['recalled'] >= 0).any())
        self.assertEqual(f.age.tolist(), [-1]*4)
        self.assertEqual(f.tick, 17)
        np.testing.assert_array_equal(f.state['weights'], self.fit['weights'])

    def test_scorer_charges_probe_time_and_catches_wrong_recall(self):
        w = self.w
        log = ex._new_log(4)
        k = self.tape['index']
        t = np.flatnonzero(w['event'][k])[0]
        log['near'][-1, k, t] = True
        log['probe'][-1, k, t] = True
        tags = np.zeros((4, 4), int)
        recalls = np.full(4, -1, int)
        recalls[k] = 0
        ex._memory_audit(log, tags, w, t, dict(recalled=recalls, saved=np.full(4, -1)))
        totals = ex._scores(w, log)
        self.assertEqual(totals['bank']['wrong']['correct'], 1)
        self.assertEqual(totals['occupancy']['memory']['correct'], 1)
        self.assertEqual(totals['free']['memory']['correct'], 383)

    def test_blind_frames_have_real_denominator(self):
        w = scene.world('018', 1597660, 4)
        log = ex._new_log(4)
        log['tracking'][:] = w['visible']
        self.assertEqual(ex._scores(w, log)['sampled']['memory'], dict(correct=0, n=24))

    def test_device_cost_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest('No local PyTorch')
        if not torch.cuda.is_available():
            self.skipTest('No local CUDA')
        self.assertEqual(ex.fixture(self.base, 4, torch, True), ex.fixture(self.base, 4))


if __name__ == '__main__':
    unittest.main()
