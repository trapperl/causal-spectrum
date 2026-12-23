"""Instrument which devices the verification loop actually pays to read."""
import unittest

import numpy as np

from source_policy import calibrate, candidates, decide, replay, unlabelled


RATE = dict(hits=86,misses=14)


class SourcePolicyTests(unittest.TestCase):
    def check_reads(self, groups, votes, expected, answer, mode='both', order=None):
        if order is None:
            order = list(range(len(groups)))
        seen = []
        def read(j):
            self.assertNotIn(j,seen)
            self.assertEqual((seen+[j]),expected[:len(seen)+1])
            seen.append(j)
            return votes[j]
        result,log = decide(groups,order,read,RATE,mode=mode)
        self.assertEqual(seen,expected)
        self.assertEqual(log,[2*j+votes[j] for j in expected])
        self.assertEqual(result,answer)
        return log

    def test_unanimity_with_one_two_or_three_sources(self):
        votes = [1,1,1,0,0,0,0,1,0]
        repeated = [0,0,0,0,1,1,2,3,4]
        self.check_reads(repeated,votes,[0,1,2],1,mode='uncertain')
        self.check_reads(repeated,votes,[0,1,2],1,mode='first')
        self.check_reads(repeated,votes,[0,1,2,4,6,7,8],0)
        self.check_reads([0,0,1,2,3,4],votes,[0,1,2,3,4,5],0)
        self.check_reads([0,1,2,3,4],votes,[0,1,2],1)
        self.check_reads([0,1,2,3,4],votes,[0,1,2,3,4],1,mode='always')
        self.check_reads(repeated,votes,[0,1,2,3,4],1,mode='five')

    def test_uncertain_only_and_both_match_on_split_votes(self):
        groups = [8,6,4,8,6,4,9,9,3]
        votes = [1,1,0,1,1,1,0,1,0]
        for mode in ('both','uncertain'):
            self.check_reads(groups,votes,[0,1,2,6,8],0,mode=mode)
        # Exchange the two answer labels and give the groups different names.
        remap = [16-i for i in groups]
        self.check_reads(remap,[1-v for v in votes],[0,1,2,6,8],1)

    def test_tied_group_contributes_nothing_and_cannot_be_reused(self):
        groups = [0,0,1,0,2,3,4]
        votes = [0,1,0,0,1,1,0]
        self.check_reads(groups,votes,[0,1,2,4,5],1)
        # Stop on an overall tie when no new source exists. Honor the
        # initial raw majority in either direction.
        for bit in (0,1):
            self.check_reads([7,7,6,6,7],[bit,bit,1-bit,1-bit,1-bit],
                             [0,1,2],bit)
            self.check_reads([3]*5,[bit,bit,1-bit,1-bit,1-bit],
                             [0,1,2],bit,mode='always')

    def test_device_permutation_and_unread_future_independence(self):
        groups = [0,2,3,0,4,6,0,3,4]
        order = [3,6,0,1,2,7,8,5,4]
        votes = [1,1,1,1,0,0,1,0,0]
        for bit in (0,1):
            for j in order[5:]:
                votes[j] = bit
            self.check_reads(groups,votes,order[:5],1,order=order)

    def test_replay_normalizes_polarities_and_records_seven_reads(self):
        table = [[0,1,0],[1,0,0]]
        groups = [0,0,0,0,1,1,2,3,4]
        votes = np.array([[1,1,1,0,0,0,0,1,0]],np.uint8)
        sensor = np.arange(len(groups))[None,:]%2
        bank = dict(panel=np.array([[-1,-1,0]]),order=np.arange(len(groups))[None,:],
                    sensor=sensor,bits=sensor^votes)
        np.testing.assert_array_equal(unlabelled(table,bank),votes)
        self.assertEqual(calibrate(table,np.array([0]),bank),dict(hits=5,misses=4))
        result,logs = replay(table,groups,bank,RATE)
        np.testing.assert_array_equal(result,[0])
        self.assertEqual(logs[0,logs[0]>=0].tolist(),[1,3,5,8,12,15,16])
        with self.assertRaises(ValueError):
            candidates(table,[[0,-1,-1]])
        bad = dict(bank,sensor=np.full_like(sensor,2))
        with self.assertRaises(ValueError):
            replay(table,groups,bad,RATE)


if __name__ == '__main__':
    unittest.main()
