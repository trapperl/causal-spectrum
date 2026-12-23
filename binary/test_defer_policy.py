"""Verify saved alternatives, evidence admission and online decision timing."""
from itertools import product
import unittest

import numpy as np

from defer_policy import align, begin, context, opening, path, resume, update
from defer_train import trials
from defer_world import stream
from recovery_model import codes
from recovery_train import checkpoint


# Devices 0 and 1 share one source. Gate 0 cannot separate the two states.
CTX = dict(table=np.array([[0,0,1],[0,1,0]],np.uint8),
           labels=np.array([0,0,1,2,3],np.int32))
POLICY = dict(start=2,later=2,gate=1)


class DeferralPolicyTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.array([53,11,27,90])
        self.panel = np.tile([0,-1,-1],(4,1))
        self.initial = np.array([
            [[0,1,1],[1,1,1],[1,1,1]],  # One positive source.
            [[0,1,1],[2,1,1],[3,1,1]],  # Three positive sources.
            [[0,1,0],[1,1,0],[1,1,0]],  # One negative source.
            [[0,1,1],[1,1,1],[2,1,0]]]) # Raw majority but tied sources.
        self.first,self.answer,self.pending = begin(
            CTX,self.panel,self.initial,self.ids,POLICY)
        # Pending cases in a different order, indexed by ID only.
        self.returns = np.array([90,53,27])
        self.reports = np.array([
            [[3,1,0],[4,2,1],[4,2,0]],  # Overtake the original majority.
            [[1,1,1],[2,0,0],[2,2,0]],  # Duplicate, irrelevant, then new.
            [[2,0,0],[1,1,0],[2,0,0]]]) # Still unresolved.

    def test_interleaved_reports_and_tied_groups(self):
        np.testing.assert_array_equal(self.first,[1,1,0,1])
        np.testing.assert_array_equal(self.answer,[-1,1,-1,-1])
        p = self.pending
        self.assertEqual(set(p),{'ids','pair','margin','seen'})
        np.testing.assert_array_equal(p['ids'],[53,27,90])
        np.testing.assert_array_equal(p['pair'],[[0,1]]*3)
        np.testing.assert_array_equal(p['margin'],[1,-1,0])
        np.testing.assert_array_equal(p['seen'],[1,1,3])
        out = resume(CTX,p,self.returns,self.reports,POLICY)
        np.testing.assert_array_equal(out['answer'],[1,-1,0])
        np.testing.assert_array_equal(out['when'],[3,-1,2])
        np.testing.assert_array_equal(out['visits'],[[0,0,1],[0,0,0],[1,1,0]])
        np.testing.assert_array_equal(out['margin'],[2,-1,-2])
        np.testing.assert_array_equal(p['margin'],[1,-1,0])

    def test_old_new_and_nondiscriminating_reports(self):
        p = self.pending
        event = np.array([[0,1,1],[2,1,0],[3,0,1]])
        for gate in range(4):
            old,new = bool(gate & 2),bool(gate & 1)
            margin,seen,use = update(CTX,p['pair'],p['margin'],p['seen'],event,gate)
            np.testing.assert_array_equal(use,[old,new,False])
            np.testing.assert_array_equal(margin,[1+old,-1-new,0])
            np.testing.assert_array_equal(seen,[1,3 if new else 1,3])

    def test_missing_duplicate_and_malformed_handles(self):
        ids = self.pending['ids']
        for invalid in ([90,53],[90,53,90],[90,53,18],[90,53,27,1]):
            with self.assertRaises(ValueError):
                align(ids,np.array(invalid))
        with self.assertRaises(ValueError):
            align(np.array([90,90,27]),self.returns)
        with self.assertRaises(ValueError):
            align(ids,self.returns[:,None])
        with self.assertRaises(ValueError):
            align(ids[:,None],self.returns)
        for malformed in (self.ids[:-1], self.ids[:,None], np.array([11,11,27,90])):
            with self.assertRaises(ValueError):
                begin(CTX,self.panel,self.initial,malformed,POLICY)
        for malformed in (self.reports[:2], self.reports[:,:,:2], self.reports[:,0]):
            with self.assertRaises(ValueError):
                resume(CTX,self.pending,self.returns,malformed,POLICY)
        empty = ids[:0]
        out = resume(CTX,{k:v[:0] for k,v in self.pending.items()},
                     empty,self.reports[:0],POLICY)
        self.assertEqual(out['visits'].shape,(0,3))

    def test_prefix_causality_and_no_commit_on_silence(self):
        p = self.pending
        policy = dict(POLICY,later=1)
        full = resume(CTX,p,self.returns,self.reports,policy)
        np.testing.assert_array_equal(full['when'],[3,-1,1])
        for end in range(4):
            partial = resume(CTX,p,self.returns,self.reports[:,:end],policy)
            np.testing.assert_array_equal(partial['visits'],full['visits'][:,:end])
            for name in ('answer','when'):
                expected = np.where(full['when']<=end,full[name],-1)
                np.testing.assert_array_equal(partial[name],expected)

    def test_training_replay_matches_streaming_for_all_thresholds(self):
        data = stream(11,'fresh',1,64)
        n = 32
        panel,ini,reports = (data[k][:n] for k in ('panel','initial','mix'))
        truth = codes(checkpoint(11),data['reference'][:n])
        ids = np.arange(n)
        for unit in ('group','device'):
            ctx = context(11,unit)
            state = opening(ctx,panel,ini)
            self.assertTrue((state[0]==truth[:,None]).any(1).all())
            for gate in range(4):
                scores,changes = path(ctx,state,reports,gate)
                for start,later in product(range(1,5),range(1,7)):
                    policy = dict(gate=gate,start=start,later=later)
                    _,answers,p = begin(ctx,panel,ini,ids,policy)
                    np.testing.assert_array_equal(np.flatnonzero(answers==-1),p['ids'])
                    order = p['ids'][::-1]
                    final = resume(ctx,p,order,reports[order],policy)
                    tick = np.zeros(n,dtype=int)
                    tick[p['ids']] = final['when']
                    answers[p['ids']] = final['answer']
                    terminal,t = trials(scores,changes,start,later)
                    predicted = state[0][ids,(terminal>0).astype(int)].astype(int)
                    np.testing.assert_array_equal(tick,t)
                    np.testing.assert_array_equal(answers,np.where(t<0,-1,predicted))


if __name__=='__main__':
    unittest.main()
