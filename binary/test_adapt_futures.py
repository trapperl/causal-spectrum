"""088. Independent branch, commitment, weighting and scoring checks."""
import copy
import unittest
from unittest.mock import patch

import numpy as np

import adapt_futures as f
import lag_core


class Futures(unittest.TestCase):
    def test_all_possible_single_changes_once(self):
        paths = f._paths(np.arange(3,dtype='u1'))
        for k in range(3):
            expected = {(k,)*8}
            for step in range(8):
                for dest in range(3):
                    if dest!=k:
                        expected.add((k,)*step+(dest,)*(8-step))
            self.assertEqual(expected,set(map(tuple,paths[:,k].T)))
            self.assertEqual(len(expected),17)
            for j in range(3):
                self.assertTrue((paths[:,k,j]==(k+j)%3).all())

    def test_mass_and_control_semantics(self):
        end = np.ones((2,17,1,1),dtype='u1')
        end[:,0]=0
        end[:,2]=2
        w = f._weights(3,np.array([0,2]))
        v = f._votes(end,w,False)[...,0,0]
        self.assertEqual(v[1].tolist(),[[80,45,3],[1,0,0],[1,15,1],[64,15,1],
                                        [80,24,24],[1,0,0]])
        self.assertEqual(v[0,0].tolist(),[112,15,1])
        self.assertTrue((v.sum(2)==f._denoms(3)).all())
        # When inferred risk is below one half, only the probabilities can change.
        self.assertTrue((v[:,0].argmax(1)==v[:,1].argmax(1)).all())

    def test_first_three_replay_086_and_real_branch(self):
        lut = np.random.default_rng(98).integers(3,size=f.flow.KEYS,dtype='u1')
        shifts = f.flow._shifts(f.flow.FIT_ORDER)
        x,rain,cmd = f.switch._public(456,2,8)
        args = lut,shifts,x,rain[:8],cmd[:8]
        paths = f._paths(np.array([2,1]))
        branch,_ = f._branch(*args,paths,f._weights(1,np.array([0,1])),False)
        old = f.switch._cpu(*args)
        for i in range(2):
            for j in range(3):
                np.testing.assert_array_equal(branch[:,i,j],old[:,i,paths[0,i,j]])
        # Path 9 changes at the fifth step. Continue from its own fourth frame.
        tail = f.switch._cpu(lut,shifts,branch[3,:,9],rain[4:8],cmd[4:8])
        for i in range(2):
            np.testing.assert_array_equal(branch[:4,i,9],branch[:4,i,0])
            np.testing.assert_array_equal(branch[4:,i,9],tail[:,i,paths[4,i,9]])

    def test_lock_precedes_reveal_and_risk_uses_only_observations(self):
        def run(revealed,hidden):
            events,weights,locked = [],[],[]
            def forecast(x,rain,cmd,*branch):
                if not branch:
                    return np.broadcast_to(np.arange(3,dtype='u1')[None,None,:,None,None],
                                           (1,len(x),3,*x.shape[1:])).copy()
                codes,w = branch
                weights.append(w.tolist())
                return (codes,np.broadcast_to(f._votes(codes[-1,:,:,None,None],w,False),
                        (len(x),6,3,*x.shape[1:])).copy())
            def reveal(frame,*_):
                events.append('reveal')
                return np.full_like(frame,next(revealed)),np.ones_like(frame,bool)
            def lock(*args):
                events.append('lock')
                x = original(*args)
                self.assertFalse(x.flags.writeable)
                locked.append(x.copy())
                return x
            original = f._commit
            schedule = np.full((16,2),hidden,'u1')
            with patch.object(f.switch,'_laws',return_value=(np.zeros(1,'u1'),schedule)), \
                    patch.object(f.switch,'_reference',reveal),patch.object(f,'_commit',lock):
                f._experiment(123,1,16,forecast)
            self.assertEqual(events,['reveal']+(['lock']+['reveal']*8)*2)
            return weights,locked

        a,pa = run(iter([0]*17),0)
        b,pb = run(iter([0,1]+[0]*15),1)
        c,pc = run(iter([0]*17),2)
        self.assertEqual(a,[[[64,1]],[[80,1]]])
        self.assertEqual(b,[[[64,1]],[[64,2]]])
        self.assertEqual(c,a)
        np.testing.assert_array_equal(pa[0],pb[0])
        np.testing.assert_array_equal(pa,pc)
        self.assertFalse(np.array_equal(pa[1],pb[1]))

    def test_mask_rim_and_normalized_brier(self):
        y = np.zeros((2,6,5),'u1')
        y[:,2,1] = 1
        y[:,1] = 1
        e = np.zeros((2,17,6,5),'u1')
        e[:,1:,2,1] = 1
        votes = f._votes(e,f._weights(0,np.zeros(2,int)),False)
        rows = f._counts(votes,0,y,y==1)
        self.assertEqual(rows[0,1,:5].tolist(),[1,0,2*64**2,0,2])
        summary = f._summarize(rows[:,None,1],np.ones((2,1),bool))
        self.assertAlmostEqual(summary['brier']['weighted'],.8**2)
        self.assertAlmostEqual(summary['brier']['single'],1)
        self.assertAlmostEqual(summary['paired_brier']['single']['gain'],.36)

    def test_review_and_reject_tampered_counts(self):
        ex = lag_core.Experiment('cpu')
        with patch.dict(f.SIZES,smoke=(4,2,64)):
            r = f.run('smoke',313,ex)
            def review(x):
                f.verify('smoke',313,x,ex.records,ex.selections)
            review(r)
            self.assertIsNone(r['decision'])
            self.assertEqual(r['disrupted']['sensitive']['blocks'],6)
            self.assertEqual(r['uninterrupted']['interior']['blocks'],10)
            self.assertEqual(set(f._stats(r,True)['decision']),
                             {'overall','interior','stable','disrupted','passed',
                              'learned_risk','branch_timing'})
            bad = copy.deepcopy(r)
            bad['overall']['sensitive']['paired_brier']['single']['gain'] += 1e-6
            with self.assertRaises(ValueError):
                review(bad)
            bad = copy.deepcopy(r)
            bad['blocks'][0][0][1][2] += 1
            bad['evidence_sha256'] = f._evidence(bad)
            with self.assertRaises(ValueError):
                review(bad)

    def test_cuda_all_steps_and_integer_masses(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        lut = np.random.default_rng(75).integers(3,size=f.flow.KEYS,dtype='u1')
        x,rain,cmd = f.switch._public(999,3,8)
        args = (lut,f.flow._shifts(f.flow.FIT_ORDER),x,rain[:8],cmd[:8],
                f._paths(np.array([1,2,0])),f._weights(10,np.array([1,3,2])))
        for a,b in zip(f._branch(*args,False),f._branch(*args,True)):
            np.testing.assert_array_equal(a,b)
