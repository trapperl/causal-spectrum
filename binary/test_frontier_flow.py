"""084. External interventions, hidden memory, exact transitions and held forecasts."""
from unittest.mock import patch
import unittest

import numpy as np

import frontier_flow as f
import lag_core


class Flow(unittest.TestCase):
    def test_actions_and_inputs(self):
        a,r,p = f.inputs(972,3,8)
        self.assertEqual(p.T.tolist(),[[0]*8,[1]*8,[0]*4+[1]*4,[1]*4+[0]*4])
        self.assertTrue((a[:,[0,-1]]==2).all() and (a[:,:,[0,-1]]==2).all())
        self.assertTrue((a[:,[1,-2],1:-1]!=2).all())
        self.assertEqual(r.shape,(8,3,126))
        np.testing.assert_array_equal(r,f.inputs(972,3,8)[1])

    def test_actual_edits_do_not_score_as_movement(self):
        a = np.zeros((1,128,128),np.uint8)
        a[0,1,4] = 1
        a[0,-2,5] = 1
        old = f._initial(a)
        rain = np.zeros((1,126),bool)
        rain[0,3:6] = True
        before = a.copy()
        new = f._force(old,rain)
        np.testing.assert_array_equal(before,a)
        self.assertTrue((new[...,1,4:7]==1).all() and (new[...,-2,:]==0).all())
        edits = f._edits(old,rain)
        self.assertTrue((edits[...,0]==2).all() and (edits[...,1]==1).all())
        np.testing.assert_array_equal(f._inside(old),f._inside(new))

    def test_ternary_compilation_and_stride_order(self):
        class Echo:
            def predict(self, x):
                self.seen = x
                return x[:,0]
        echo = Echo()
        f.compile_rule(echo)
        keys = (echo.seen*(3**np.arange(10,-1,-1))).sum(1)
        np.testing.assert_array_equal(keys,np.arange(3**11))
        start,rain,plans = f.inputs(98,2,4)
        first = f._force(f._initial(start),rain[0])
        shifts = f._shifts(f.FIT_ORDER)
        for i,k in enumerate(shifts):
            rule = echo.seen[:,i]
            frames = f._cpu(rule,shifts,start,rain[:1],plans[:1])
            if k=='material':
                self.assertTrue((frames[0]==np.arange(3)[None,:,None,None,None]).all())
            elif k is None:
                self.assertTrue((frames[0]==plans[0][None,None,:,None,None]).all())
            else:
                stored = f.FIT_ORDER[i-(i>3)]-128
                rows = round(stored/64)
                dx = stored-rows*64
                expected = first[...,2+rows:126+rows,1+dx:127+dx]
                np.testing.assert_array_equal(f._inside(frames[0]),expected)

    def test_transition_requires_both_endpoints(self):
        old = np.array([0,1,1,0,0],np.uint8).reshape(1,1,1,1,5)
        new = np.array([1,0,1,1,0],np.uint8).reshape(old.shape)
        before = np.array([0,2,0,0,0],np.uint8).reshape(old.shape)
        after = np.array([1,0,1,0,0],np.uint8).reshape(old.shape)
        out = f._motion(old,new,old!=new,before,after)
        self.assertEqual(out.tolist(),[[[1,4]]])

    def test_memory_views_and_blind_tie(self):
        x = np.arange(3,dtype=np.uint8).reshape(1,3,1,1,1)
        views = f._views(x,np.array([[2,0,1]]))
        self.assertEqual(views['memory'].ravel().tolist(),[2,0,1])
        self.assertEqual(views['swapped'].ravel().tolist(),[1,2,0])
        self.assertEqual(views['blind'].item(),0)
        x[:,0] = 2
        self.assertEqual(f._views(x,np.array([[0,1,2]]))['blind'].item(),2)

    def test_order_and_record(self):
        events = []
        choose,reference = f.hidden.choose,f._reference

        def choices(predicted,memory):
            events.append('choices')
            self.assertFalse(predicted.flags.writeable or memory.flags.writeable)
            return choose(predicted,memory)

        def scoring(*args):
            events.append('scoring')
            self.assertFalse(args[3].flags.writeable)
            return reference(*args)

        seed = 15190184
        with patch.dict(f.SIZES,smoke=(2,2,4)):
            ex = lag_core.Experiment('cpu')
            with patch.object(f.hidden,'choose',choices), patch.object(f,'_reference',scoring):
                r = f.run('smoke',seed,ex)
            self.assertEqual(events,['choices','scoring'])
            f.verify('smoke',seed,r,ex.records,ex.selections)
            self.assertIsNone(r['decision'])
            self.assertTrue(f._stats(r, True)['decision']['activity'])
            quarter = r['active']
            r['active'] = np.zeros_like(quarter).tolist()
            self.assertFalse(f._stats(r,True)['decision']['activity'])
            r['active'] = quarter
            r['mass']['truth'][0][0][0] += 1
            with self.assertRaises(ValueError):
                f.verify('smoke',seed,r,ex.records,ex.selections)
            r['mass']['truth'][0][0][0] -= 1
            r['movement_iou']['memory'][0] += .1
            with self.assertRaises(ValueError):
                f.verify('smoke',seed,r,ex.records,ex.selections)

    def test_cuda_rollout(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        lut = np.random.default_rng(21).integers(3,size=f.KEYS,dtype=np.uint8)
        args = f.inputs(241,2,8)
        path,times = f._forecast(('cpu','cuda'),lut,f.FIT_ORDER,*args)
        self.assertEqual(path.shape,(8,2,3,4,128,128))
        self.assertEqual(set(times),{'cpu','cuda'})
