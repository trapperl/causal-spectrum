"""Continuity with the previous queue and checks on paired interventions."""
import unittest

import numpy as np

from change_world import observe, pending
from defer_world import stream
from evidence_world import table
from recovery_verify import key
from sense_world import SEEDS
from source_world import groups, sample


class ChangeWorldTests(unittest.TestCase):
    def test_original_queue_including_ties(self):
        counts = []
        for seed in SEEDS:
            d = pending(seed)
            pair,margin = d['pair'],d['margin']
            self.assertTrue((np.diff(d['rows'])>0).all())
            self.assertTrue((np.abs(margin)<2).all())
            for name in ('first','truth'):
                self.assertTrue((pair==d[name][:,None]).any(1).all())
            counts.append([len(pair),int((margin==0).sum()),
                           int((d['first']==d['truth']).sum())])
        self.assertEqual(counts,[[3402,882,2598],[3502,1040,2676],
                                 [3428,945,2661],[3460,919,2681],[3601,1051,2738]])

    def test_opening_in_physical_coordinates(self):
        # Reconstruct the raw majority and source-collapsed margin separately
        # from the frozen policy. The initial panel fixes the complementary pair.
        seed = 33
        original = stream(seed,'fresh',3,91)
        d = pending(seed,'fresh',3,91)
        _,lookup = key(seed)
        state = original['factors'] @ [4,2,1]
        device,gate,bit = original['initial'].transpose(2,0,1)
        correct = table(seed)[state[:,None],gate] == bit
        first = np.where(correct.sum(1)>=2,state,7-state)
        group = np.array(groups(seed))[device]
        votes = np.zeros((len(state),group.max()+1),np.int16)
        np.add.at(votes,(np.arange(len(state))[:,None],group),np.where(correct,1,-1))
        strength = np.sign(votes).sum(1)
        rows = np.flatnonzero(np.abs(strength)<2)
        np.testing.assert_array_equal(d['rows'],rows)
        np.testing.assert_array_equal(d['first'],lookup[first[rows]])
        np.testing.assert_array_equal(d['truth'],lookup[state[rows]])
        right = d['pair'][:,1]==d['truth']
        np.testing.assert_array_equal(d['margin'],np.where(right,1,-1)*strength[rows])

    def test_follows_the_original_sampler(self):
        seed = 22
        _,lookup = key(seed)
        state = np.tile(np.arange(8),20)
        pair = lookup[np.column_stack([state,7-state])]
        which = np.tile([0,1,0],(len(state),1))
        reports = observe(seed,pair,which,53)
        self.assertEqual(reports.shape,(len(state),3,3,3))
        self.assertEqual(reports.dtype,np.uint8)
        for t,physical in enumerate((state,7-state,state)):
            factors = (physical[:,None] >> [2,1,0]) & 1
            bank = sample(seed,factors,(53<<64) | (88301<<32) | t)
            device = bank['order'][:,:3]
            np.testing.assert_array_equal(reports[:,t,:,0],device)
            for j,name in enumerate(('sensor','bits'),1):
                expected = np.take_along_axis(bank[name],device,axis=1)
                np.testing.assert_array_equal(reports[:,t,:,j],expected)

    def test_no_timing_or_device_leak(self):
        pair = pending(11,repeats=1)['pair']
        a = np.zeros((len(pair),9),np.uint8)
        b = np.arange(9)[None,:] >= (np.arange(len(pair))%10)[:,None]
        for mode in ('shared','independent','global','rewired'):
            baseline = observe(11,pair,a,43,mode)
            changed = observe(11,pair,b,43,mode)
            expected = baseline.copy()
            expected[:,:,:,2] ^= b[:,:,None]
            np.testing.assert_array_equal(changed,expected)
            np.testing.assert_array_equal(changed[:,:4],observe(11,pair,b[:,:4],43,mode))
            np.testing.assert_array_equal(changed,observe(11,pair[:,::-1],~b,43,mode))

    def test_errors_share_an_upstream_only_within_a_tick(self):
        seed = 44
        pair = pending(seed)['pair']
        reports = observe(seed,pair,np.zeros((len(pair),6),np.uint8),28)
        device,gate,bit = reports.transpose(3,0,1,2)
        state = np.argsort(key(seed)[1])[pair[:,0]]
        error = bit ^ table(seed)[state[:,None,None],gate]
        source = np.array(groups(seed))[device]
        same = source[:,:,0]==source[:,:,1]
        # Local errors disagree at about 5.8%. Independent readings disagree
        # at about 24.5%, including repeat visits to the same source later.
        mismatch = error[:,:,0]!=error[:,:,1]
        self.assertTrue(.03 < mismatch[same].mean() < .09)
        self.assertTrue(.21 < mismatch[~same].mean() < .28)
        repeat = source[:,1:,:]==source[:,:-1,:]
        later = error[:,1:,:]!=error[:,:-1,:]
        self.assertTrue(.21 < later[repeat].mean() < .28)

    def test_invalid_trajectories_and_keys(self):
        for pair,which,split in [([[0,1]],[[0]],1),([[8,7]],[[0]],1),
                                 ([[0,7]],[[2]],1),([[0,7]],[[0],[1]],1),
                                 ([[0,7]],[[0]],-1),([[0,7]],[[0]],True)]:
            with self.assertRaises(ValueError):
                observe(11,pair,which,split)


if __name__=='__main__':
    unittest.main()
