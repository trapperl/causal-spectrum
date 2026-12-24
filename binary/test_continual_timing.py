"""090. Train-only timing, causal forecasts, exact scores and record integrity."""
from copy import deepcopy
from unittest.mock import patch
import unittest

import numpy as np

import continual_timing as t
import lag_core


class Timing(unittest.TestCase):
    def test_age_at_issue_and_learned_counts(self):
        memory = np.zeros((33,2),int)
        memory[6:,0] = 1
        memory[9:,0] = 2
        memory[16:,1] = 1
        memory[25:,1] = 0
        age,change = t._history(memory)
        np.testing.assert_array_equal(age,[[0,0],[2,8],[7,0],[15,8]])
        np.testing.assert_array_equal(change,[[1,0],[1,1],[0,0],[0,1]])
        table = t._clock(memory)
        np.testing.assert_array_equal(table[:4],[[2,2],[1,0],[0,2],[1,0]])
        np.testing.assert_array_equal(table[-1],[4,4])
        # The estimator can assign a nonzero rate even at age zero.
        w = t._weights(table,np.array([0,8]),1,np.array([1,0]))
        np.testing.assert_array_equal(w[0],[[96,3],[64,2],[128,5],[64,1],[1,0]])
        np.testing.assert_array_equal(w[1,0],[64,3])

    def test_unseen_age_prior_and_no_label_access(self):
        memory = np.zeros((65,2),int)
        with patch.object(t.switch,'_laws',side_effect=AssertionError):
            clock = t._clock(memory)
            age = np.array([0,5,32,53])
            w = t._weights(clock,age,7,np.zeros(4,int))
        np.testing.assert_array_equal(clock[-1],[16,0])
        np.testing.assert_array_equal(w[[1,3],0],w[[1,3],3])
        self.assertTrue((w[:,2,:]==w[0,2,:]).all())
        np.testing.assert_array_equal(t._den(w)[:,1],np.full(4,16*12))

    def test_lock_before_observation_and_no_lookahead(self):
        def trial(jump_at,secret):
            events,issued = [],[]
            lut = np.arange(3,dtype='u1')[None,None,:,None,None]
            def forecast(frame,rain,cmd,*branch):
                if not branch:
                    return np.broadcast_to(lut,(1,len(frame),3,*frame.shape[1:])).copy()
                codes,w = branch
                events.append('lock')
                issued.append((codes.copy(),w.copy()))
                votes = np.zeros((len(frame),len(t.METHODS),3,*frame.shape[1:]),'i4')
                votes[:,:,0] = t._den(w)[:,:,None,None]
                return codes,votes
            revealed = iter([0]*jump_at+[1]*(17-jump_at))
            def observe(frame,*_):
                events.append('observe')
                return np.full_like(frame,next(revealed)),np.ones_like(frame,bool)
            clock = np.arange(10,dtype='i4').reshape(5,2)
            clock.setflags(write=False)
            with patch.object(t.switch,'_reference',observe),patch.object(
                    t.switch,'_laws',return_value=(np.zeros(1,'u1'),np.full((16,2),secret,'u1'))):
                t._world(91,1,16,forecast,clock)
            self.assertEqual(events,['observe']+(['lock']+['observe']*8)*2)
            return issued
        a,b,c = trial(8,0),trial(9,0),trial(8,2)
        for i in range(2):
            np.testing.assert_array_equal(a[0][i],b[0][i])
            np.testing.assert_array_equal(a[0][i],c[0][i])
            np.testing.assert_array_equal(a[1][i],c[1][i])
            self.assertFalse(np.array_equal(a[1][i],b[1][i]))

    def test_all_endpoints_and_original_controls(self):
        x,rain,cmd = t.switch._public(744,2,8)
        lut = np.random.default_rng(9).integers(3,size=t.flow.KEYS,dtype='u1')
        w = t._weights(np.array([[1,7],[4,8],[5,15]],'i4'),np.array([0,5]),1,np.array([0,1]))
        args = (lut,t.flow._shifts(t.flow.FIT_ORDER),x,rain[:8],cmd[:8],
                t.paths._paths(np.array([1,2])))
        frames,votes = t._branch(*args,w,False)
        for j in range(len(t.METHODS)):
            expected = t.paths._votes(frames[-1],w[:,j],False)[:,0]
            np.testing.assert_array_equal(votes[:,j],expected)

    def test_variable_mass_brier_and_mask(self):
        truth = np.zeros((2,6,5),'u1')
        truth[:,2,1] = 1
        truth[:,1] = 1
        w = t._weights(np.array([[4,1],[1,1],[5,2]],'i4'),np.array([0,4]),1,np.array([0,1]))
        votes = np.zeros((2,5,3,6,5),'i4')
        den = t._den(w)
        votes[:,:,0] = den[:,:,None,None]
        votes[:,:,1,2,1] = 16*w[:,:,1]
        votes[:,:,0,2,1] -= 16*w[:,:,1]
        counts = t._counts(votes,w,truth,truth==1)
        np.testing.assert_array_equal(counts[:,1,0],[1,1])
        scored = t._summarize(counts[:,None,1],den[:,None],np.ones((2,1),bool))
        self.assertAlmostEqual(scored['brier']['elapsed'],(.8**2+(5/7)**2)/2)
        self.assertAlmostEqual(scored['brier']['fixed'],.8**2)
        self.assertEqual(scored['brier']['single'],1.)

    def test_review_reconstructs_timing_and_scores(self):
        ex = lag_core.Experiment('cpu')
        with patch.dict(t.SIZES,smoke=(4,2,2,64)):
            r = t.run('smoke',25,ex)
            def verify(record):
                t.verify('smoke',25,record,ex.records,ex.selections)
            verify(r)
            self.assertNotEqual(r['timing_seed'],r['seed'])
            self.assertIsNone(r['decision'])
            self.assertEqual(set(t._stats(r,True)['decision']),
                             {'event','single','timing','stable','passed','beats_fixed'})
            bad = deepcopy(r)
            bad['clock'][0][0] += 1
            bad['evidence_sha256'] = t._evidence(bad)
            with self.assertRaisesRegex(ValueError,'learned counts'):
                verify(bad)
            bad = deepcopy(r)
            bad['evaluation']['weights_sha256'] = '0'*64
            bad['evidence_sha256'] = t._evidence(bad)
            with self.assertRaisesRegex(ValueError,'risk replay'):
                verify(bad)
            bad = deepcopy(r)
            bad['overall']['sensitive']['paired_brier']['fixed']['gain'] += .002
            with self.assertRaisesRegex(ValueError,'statistic'):
                verify(bad)

    def test_cuda_clock_and_rollout(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        rng = np.random.default_rng(919)
        memory = rng.integers(3,size=(65,3))
        clock = t._clock(memory)
        np.testing.assert_array_equal(clock,t._clock(memory,True))
        w = t._weights(clock,np.array([0,8,10]),3,np.array([0,2,1]))
        lut = rng.integers(3,size=t.flow.KEYS,dtype='u1')
        x,rain,cmd = t.switch._public(252,3,8)
        args = (lut,t.flow._shifts(t.flow.FIT_ORDER),x,rain[:8],cmd[:8],t.paths._paths(memory[0]),w)
        for expected,actual in zip(t._branch(*args,False),t._branch(*args,True),strict=True):
            np.testing.assert_array_equal(actual,expected)
