"""086. Causal ordering, matched controls, held paths and directional recovery."""
from unittest.mock import patch
import unittest

import numpy as np

import expand_switch as s
import lag_core


class Switch(unittest.TestCase):
    def test_schedules(self):
        for n,steps in [(6,32),(8,48),(24,128)]:
            initial,laws = s._laws(321,n,steps)
            self.assertTrue((laws[:,n:]==initial).all())
            self.assertTrue((laws[0,:n]==initial).all())
            change,age = s._ages(initial,laws)
            self.assertEqual(age.shape,(steps,2*n))
            self.assertTrue((age[:,n:]==5).all())
            for i in range(n):
                idx = np.flatnonzero(change[:,i])
                self.assertEqual(len(idx),3)
                self.assertGreaterEqual(np.diff(np.r_[0,idx,steps]).min(),steps//8)
                self.assertTrue((age[idx,i]==1).all())
                self.assertTrue((age[idx+1,i]==2).all())
                self.assertTrue((age[idx+3,i]==3).all())

    def test_prediction_precedes_reveal(self):
        events = []
        commit,reference,observe = s._commit,s._reference,s._observe
        n,steps = 2,32
        def forecast(x,rain,cmd):
            events.append('path' if len(cmd)==8 else 'one')
            if len(x)==n*2:
                np.testing.assert_array_equal(cmd[:,:n],cmd[:,n:])
                np.testing.assert_array_equal(rain[:,:n],rain[:,n:])
            return np.broadcast_to(x[None,:,None],(len(cmd),len(x),3,s.SIDE,s.SIDE)).copy()
        def lock(*args):
            events.append('lock')
            answer = commit(*args)
            self.assertFalse(answer.flags.writeable)
            return answer
        def reveal(*args):
            events.append('reveal')
            return reference(*args)
        def update(*args):
            events.append('update')
            return observe(*args)
        with patch.object(s,'_commit',lock),patch.object(s,'_reference',reveal), \
                patch.object(s,'_observe',update):
            s._experiment(237,n,steps,forecast)
        expected = ['one','reveal','update']
        for t in range(steps):
            if t%8==0:
                expected.extend(['path','lock','lock'])
            expected.extend(['one','lock','reveal','update'])
        self.assertEqual(events,expected)

    def test_last_transition_updates_only_next_prediction(self):
        p = np.broadcast_to(np.arange(3,dtype=np.uint8)[None,:,None,None],(2,3,10,10))
        m = np.array([0,1])
        old = s._commit(p,m,m)
        seen = p[:,2].copy()
        seen[:,1] = 0
        seen[:,-2] = 0
        new,_ = s._observe(p,seen)
        np.testing.assert_array_equal(new,[2,2])
        now = s._commit(p,new,m)
        self.assertTrue((old[:,0]==m[:,None,None]).all())
        self.assertTrue((now[:,0]==2).all())
        np.testing.assert_array_equal(old[:,1:],now[:,1:])

    def test_motion_requires_correct_both_endpoints(self):
        old = np.zeros((1,8,8),np.uint8)
        new = old.copy()
        new[0,3,3] = 1
        new[0,1] = 1
        prior = np.repeat(old[:,None],4,1)
        prior[0,0,3,3] = 2
        now = np.repeat(new[:,None],4,1)
        out = s._counts(old,new,new==1,prior,now)
        self.assertEqual(out[0,:8].tolist(),[1,1,0,1,1,1,1,1])

    def test_open_loop_uses_own_frames(self):
        x,rain,cmd = s._public(386,2,8)
        # Force the center lookup to output the next ternary code.
        lut = (1+np.arange(s.flow.KEYS)//(3**10))%3
        path = s._cpu(lut.astype('u1'),s.flow._shifts(s.flow.FIT_ORDER),x,rain[:8],cmd[:8])
        for j,frame in enumerate(path):
            expected = (s.flow._inside(x)+j+1)%3
            self.assertTrue((s.flow._inside(frame)==expected[:,None]).all())

    def test_records_and_directional_counts(self):
        seed = 137
        ex = lag_core.Experiment('cpu')
        with patch.dict(s.SIZES,smoke=(4,2,32)):
            r = s.run('smoke',seed,ex)
            s.verify('smoke',seed,r,ex.records,ex.selections)
            self.assertEqual(r['open_eight']['steps'],8)
            self.assertEqual(r['phases']['surprise']['steps'],6)
            self.assertEqual(r['phases']['static']['steps'],64)
            types = r['memory']['by_direction']
            self.assertEqual(len(types),6)
            self.assertEqual(sum(v['events'] for v in types.values()),6)
            self.assertIsNone(r['decision'])
            r['memory']['after_one'] += .2
            with self.assertRaises(ValueError):
                s.verify('smoke',seed,r,ex.records,ex.selections)
            r['memory']['after_one'] -= .2
            r['by_event'][0][0][0][0] += 1
            r['evidence_sha256'] = s._evidence(r)
            with self.assertRaises(ValueError):
                s.verify('smoke',seed,r,ex.records,ex.selections)

    def test_cuda_paths(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        lut = np.random.default_rng(321).integers(3,size=s.flow.KEYS,dtype='u1')
        x,rain,cmd = s._public(378,3,8)
        args = lut,s.flow._shifts(s.flow.FIT_ORDER),x,rain[:8],cmd[:8]
        np.testing.assert_array_equal(s._cpu(*args),s._cuda(*args))
