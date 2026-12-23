"""082. Verify exact compilation, portability and lock-before-physics evaluation."""
import unittest
from unittest.mock import patch

import numpy as np

import lag_core
import next_long as s


class LongForecast(unittest.TestCase):
    def test_stride_map_and_branch_pairing(self):
        for k in range(256):
            self.assertEqual(s.displacement(k,64), k-128)
        self.assertIsNone(s.displacement(256,128))
        for side in s.SIDES:
            self.assertEqual([s.displacement(k,side) for k in s.FIT_ORDER],
                             [0,-side,side,-1,None,-side-1,1,-side+1,side+1,side-1])
        actions = s._plans(7137,5,28)
        np.testing.assert_array_equal(actions[:,::2],1-actions[:,1::2])
        np.testing.assert_array_equal(actions,np.repeat(actions[::4],4,axis=0))

    def test_compiled_predictions_match_original_voter_on_every_step(self):
        x,y,b = s.world.training(191,2,64)
        groups = s.world._groups(s.FIT_ORDER)
        model = lag_core.Experiment('cpu').fit('check',x,y,groups,3)
        lut = s.compile_rule(model,s.FIT_ORDER)
        commands = s._plans(619,1,4)
        direct = s.world.forecast(model,b,commands)
        path,_ = s._both(('cpu',),lut,s.FIT_ORDER,64,b,commands)
        np.testing.assert_array_equal(path,direct)
        self.assertFalse(path.flags.writeable)

    def test_shift_control_and_free_feedback(self):
        # A tuple table that always copies its second component (above).
        lut = (np.arange(s.KEYS)//(3**8)%3).astype(np.uint8)
        start = np.zeros((2,128,128),np.uint8)
        start[0,13,12] = 1
        commands = s._plans(960,1,4)
        for stride in (64,128):
            path,_ = s._both(('cpu',),lut,s.FIT_ORDER,stride,start,commands)
            for t,frame in enumerate(path,1):
                self.assertEqual(frame[0].argmax(),13*128+12+stride*t)
                self.assertFalse(frame[1].any())

    def test_motion_and_settling(self):
        start = np.zeros((4,8,8),np.uint8)
        start[:,3,3] = 1
        moved = start.copy()
        moved[::2] = np.roll(moved[::2],1,axis=1)
        path = np.stack([moved,moved,moved,moved])
        counts = s._counts(path,path,start)
        scores = s._metrics(counts,np.ones(2),4,8)
        self.assertEqual(scores['all']['change_iou'],1)
        self.assertEqual(scores['all']['transition_iou'],1)
        self.assertEqual(scores['all']['divergent_accuracy'],1)
        self.assertEqual(scores['4']['active_fraction'],0)
        self.assertIsNone(scores['4']['transition_iou'])
        copy = s._counts(np.broadcast_to(start,path.shape),path,start)
        self.assertEqual(s._metrics(copy,np.ones(2),4,8)['all']['change_iou'],0)

    def test_orders_and_audit(self):
        events = []
        forecast, simulate = s._both,s.world.reference
        def predict(*args):
            events.append('forecast')
            return forecast(*args)
        def truth(*args):
            events.append('test simulation')
            return simulate(*args)
        seed = 15180282
        ex = lag_core.Experiment('cpu')
        with patch.dict(s.SIZES,smoke=(2,2,4)), patch.object(s,'_both',predict), \
                patch.object(s.world,'reference',truth):
            result=s.run('smoke',seed,ex)
            self.assertIsNone(result['decision'])
            self.assertEqual(events,['forecast']*5+['test simulation']*3)
            s.verify('smoke',seed,result,ex.records,ex.selections)
            result['sizes']['256']['metrics']['mapped']['all']['change_iou'] += .1
            with self.assertRaises(ValueError):
                s.verify('smoke',seed,result,ex.records,ex.selections)

    def test_boundaries_are_inclusive_but_gains_required(self):
        values = dict(mapped={'128':dict(change_iou=.75,relative_mass_error=.10),
                              'all':dict(change_iou=.8,divergent_accuracy=.75)})
        pairs = dict(copy=dict(supported=True),raw=dict(supported=True))
        self.assertTrue(s._decision(values,pairs,128)['passed'])
        pairs['raw']['supported'] = False
        self.assertFalse(s._decision(values,pairs,128)['passed'])
        pairs['raw']['supported'] = True
        values['mapped']['128']['relative_mass_error'] += .001
        self.assertFalse(s._decision(values,pairs,128)['passed'])

    def test_cuda_matches_all_rollout_cells(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        rng = np.random.default_rng(4518)
        lut = rng.integers(3,size=s.KEYS,dtype=np.uint8)
        a = s._plans(6645,2,8)
        start = s.sand.scenes(912,674,4,128)
        for stride in (128,64):
            path,times = s._both(('cpu','cuda'),lut,s.FIT_ORDER,stride,start,a)
            self.assertEqual(path.shape,(8,4,128,128))
            self.assertEqual(set(times),{'cpu','cuda'})
