"""Behavior, information boundaries, noise controls and recovery from a surprise."""
import unittest

from discovery_equiv import difference
from discovery_policy import ZERO,PREFIXES,learn,output,propose
from discovery_revise import reopen


class DiscoveryPolicyTests(unittest.TestCase):
    def test_history_splits_on_future_consequence(self):
        # A cycle of three. A and the empty sequence look identical now,
        # but another A gives a different answer.
        target = dict(next=[[1,0,0],[2,1,0],[0,2,0]],out=[0,0,1])
        rules = list(propose(lambda word:output(target,word)))
        self.assertGreater(len(rules),1)
        last = rules[-1]
        self.assertIn((0,),last['tests'])
        self.assertIsNone(difference(last['rule'],target))
        self.assertEqual(len(last['rule']['out']),3)

    def test_discovery_is_blind_to_test_words(self):
        queries = []
        def old(w):
            return (0,0,0)
        def ask(w):
            self.assertLessEqual(len(w),12)
            queries.append(w)
            value = w.count(2)%2
            return [value]*8+[1-value]*3
        valid = [((2,)*i+(1,)*(15-i),i%2) for i in range(16)]*6
        decision,_ = learn(old,ask,valid)
        self.assertEqual(len(queries),len(set(queries)))
        self.assertTrue(set(PREFIXES).issubset(queries))
        self.assertEqual(decision['status'],'new')
        self.assertEqual(len(decision['rule']['out']),2)
        for i in range(32,40):
            self.assertEqual(output(decision['rule'],(2,)*i),i%2)

    def test_prefer_old_or_withhold(self):
        def infer(valid):
            return learn(lambda w:(0,0,1),lambda w:[0]*7+[1]*4,valid)[0]
        consistent = [((1,)*13,0)]*96
        noise = [((1,)*13,i%2) for i in range(96)]
        self.assertEqual(infer(consistent)['status'],'old')
        self.assertEqual(infer(noise)['status'],'open')

    def test_revision_rebuilds_without_a_delay_parameter(self):
        for n in (2,11,19):
            rule = reopen([(2,0)*12],lambda w:int(len(w)>=n),[(1,)*30]*48)
            self.assertEqual(len(rule['out']),n+1)
            for j in range(33):
                self.assertEqual(output(rule,(1,)*j),int(j>=n))
        self.assertEqual(reopen([(1,2)],lambda w:0,[]),ZERO)

    def test_reopen_capacity_and_validation(self):
        self.assertIsNone(reopen([(0,)*40],lambda w:int(len(w)>=33),[],cap=32))
        self.assertIsNone(reopen([(0,)],lambda w:int(0 in w),[(1,)]*48,cap=1))

    def test_reject_bad_observation(self):
        with self.assertRaises(ValueError):
            learn(lambda w:(0,0,1),lambda w:[1,0],[])


if __name__=='__main__':
    unittest.main()
