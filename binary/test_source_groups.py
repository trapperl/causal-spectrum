"""Checks for excess co-error discovery without any simulator wiring."""
import unittest

import numpy as np

from source_groups import discover, discover_unlabeled, co_membership_score


class SourceGroupTests(unittest.TestCase):
    def test_constants_boundaries_and_direction(self):
        self.assertEqual(discover([[0,0,1,1]]),[0,1,2,3])
        x = np.arange(18)%2
        same = np.column_stack([x,x])
        # For identical nonconstant columns, squared deviation is n-1.
        self.assertEqual(discover(same[:17]),[0,1])
        self.assertEqual(discover(same),[0,0])
        self.assertEqual(discover(np.column_stack([x,1-x,x*0,x*0+1])),[0,1,2,3])
        for invalid in ([],[1,0],[[0,-1]],[[1,2]]):
            with self.assertRaises(ValueError):
                discover(invalid)

    def test_connected_components(self):
        # The first two columns are independent but each links to their OR.
        a,b = np.tile([[0,0],[0,1],[1,0],[1,1]],(64,1)).T
        self.assertEqual(discover(np.column_stack([a,b,a|b,1-a])),[0,0,0,1])

    def test_hidden_groups_and_controls(self):
        rng = np.random.default_rng(27061)
        shared = [0,1,0,2,2,3,2,4,1,0,0,1]
        for truth in (shared,list(range(12)),[0]*12):
            upstream = rng.integers(100,size=(768,12)) < 12
            local = rng.integers(100,size=(768,12)) < 3
            errors = upstream[:,truth] ^ local
            self.assertEqual(discover(errors),truth)
            shuffle = rng.permutation(12)
            labels = discover(errors[rng.permutation(768)][:,shuffle])
            score = co_membership_score(labels,np.array(truth)[shuffle])
            self.assertEqual(score['tp']+score['tn'],66)
            self.assertEqual(set(labels),set(range(len(set(truth)))))

    def test_count_once_ignore_label_names(self):
        result = co_membership_score([5,5,5,4],[8,8,1,1])
        self.assertEqual(result,dict(tp=1,fp=2,tn=2,fn=1))
        self.assertEqual(co_membership_score([0],[1]),dict(tp=0,fp=0,tn=0,fn=0))
        with self.assertRaises(ValueError):
            co_membership_score([0],[])

    def test_unlabeled_integer_cutoff(self):
        # d = 1/2, expected 32 disagreements with standard deviation 4.
        for k in (0,15,16,17,32,60):
            votes = np.zeros((64,2),np.uint8)
            votes[:k,0] = 1
            expected = [0,0] if k < 16 else [0,1]
            self.assertEqual(discover_unlabeled(votes,1,1),expected)
            big = np.int64(10**9)
            self.assertEqual(discover_unlabeled(votes,big,big),expected)
        identical = np.zeros((256,2),np.uint8)
        self.assertEqual(discover_unlabeled(identical,10,0),[0,1])
        for counts in ((0,0),(3,-1),(-1,3)):
            with self.assertRaises(ValueError):
                discover_unlabeled(identical,*counts)

    def test_unlabeled_groups_and_choice_invariance(self):
        rng = np.random.default_rng(52083)
        hidden = [0,1,0,2,3,2,3,4,4,0,1,1]
        for truth in (hidden,list(range(12)),[0]*12):
            choices = rng.integers(2,size=(768,1)).astype(bool)
            shared = rng.integers(100,size=(768,12)) < 12
            local = rng.integers(100,size=(768,12)) < 3
            votes = choices ^ shared[:,truth] ^ local
            # 12% and 3% independent flips give a 14.28% marginal error.
            self.assertEqual(discover_unlabeled(votes,8572,1428),truth)
            swapped = votes ^ (np.arange(768)[:,None]%3==0)
            self.assertEqual(discover_unlabeled(swapped,8572,1428),truth)


if __name__ == '__main__':
    unittest.main()
