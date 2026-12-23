"""Check the two temporal decoders on controlled data and brute-force paths."""
from itertools import product
import unittest

import numpy as np

from change_masked import blind_views,decode_path
from change_policy import catalogue,current,evidence,history,predict
from change_world import observe,pending
from defer_policy import context


class TestTemporalPolicy(unittest.TestCase):
    def setUp(self):
        self.tapes = np.asarray([[0,0,0,0],[0,0,1,1],[1,1,1,1],[1,1,0,0]])
        self.support = 3*(1-2*self.tapes)
        self.policy = dict(book=catalogue(self.tapes),threshold=0,penalty=1)

    def test_dictionary_reuse_and_order(self):
        self.assertEqual(catalogue(np.repeat(self.tapes[::-1],3,axis=0)),self.policy['book'])
        np.testing.assert_array_equal(history(self.tapes)[0],np.arange(4))
        r = predict(self.support,self.policy)
        np.testing.assert_array_equal(r['choice'],np.arange(4))
        np.testing.assert_array_equal(r['estimate'],[0,2,0,2])
        np.testing.assert_array_equal(predict(-self.support,self.policy)['choice'],[2,3,0,1])

    def test_projection_overrides_prior_and_missing_is_not_a_vote(self):
        # With a high enough change penalty, both raw gaps exceed the cutoff.
        # Still reject because two different pasts make identical predictions.
        mask = np.array([False,False,True,True])
        r = predict(self.support,dict(self.policy,penalty=4),mask)
        self.assertTrue((r['gap']>0).all() and r['ambiguous'].all())
        self.assertTrue((r['choice']==-1).all())
        self.assertTrue((predict(self.support,self.policy,~mask)['choice']==-1).all())
        self.assertTrue((predict(self.support,self.policy,mask & ~mask)['choice']==-1).all())
        self.assertTrue((predict(0*self.support,self.policy)['choice']==-1).all())

    def test_write_back_with_cancelling_errors(self):
        pair = np.tile([2,5],(5,1)).astype(np.uint8)
        out = current(np.array([2,5,2,5,5]),pair,np.array([0,1,2,3,-1]))
        np.testing.assert_array_equal(out,[2,2,5,5,-1])

    def test_invariance_to_candidate_and_device_order(self):
        d = pending(11,repeats=1)
        pair,first = d['pair'],d['first']
        ctx = context(11)
        reports = observe(11,pair,np.zeros((len(pair),4),int),88)
        x = evidence(ctx,pair,first,reports)
        y = evidence(ctx,pair[:,::-1],first,reports[:,:,::-1])
        np.testing.assert_array_equal(x,y)

    def test_no_source_leak_through_visible_device(self):
        ctx = dict(labels=np.array([0,0,1]),table=np.array([[0],[1]]))
        pair = np.array([[0,1]])
        first = np.array([0])
        # Third reading at t=0 shares the first source, t=1 the other source.
        reports = np.array([[[[0,0,0],[2,0,1],[1,0,0]],
                             [[0,0,0],[1,0,0],[2,0,1]]]])
        x,y = blind_views(ctx,pair,first,reports)
        np.testing.assert_array_equal(x,[[-1,1]])
        np.testing.assert_array_equal(y,[[1,-1]])
        reports[0,0,[0,2],2] ^= 1
        reports[0,1,2,2] ^= 1
        masked,hidden = blind_views(ctx,pair,first,reports)
        np.testing.assert_array_equal(masked,x)
        np.testing.assert_array_equal(hidden,-y)

    def test_dynamic_program_against_every_small_tape(self):
        n = 5
        votes = np.asarray(list(product([-2,0,2],repeat=n)))
        tapes = np.asarray(list(product([0,1],repeat=n)))
        for p in (0,1,2,3,6):
            guess = decode_path(votes,p).astype(int)
            value = ((1-2*guess)*votes).sum(1)-p*history(guess)[1]
            scores = votes @ (1-2*tapes.T)-p*history(tapes)[1]
            np.testing.assert_array_equal(value,scores.max(1))

    def test_domain(self):
        with self.assertRaises(ValueError):
            predict(self.support,self.policy,[True,False])
        with self.assertRaises(ValueError):
            predict(self.support.astype(np.uint8),self.policy)
        with self.assertRaises(ValueError):
            predict(self.support,dict(self.policy,book=[[0,1,1,0]]))
        with self.assertRaises(ValueError):
            decode_path(self.support,-1)


if __name__=='__main__':
    unittest.main()
