"""Check learned transitions, noncommuting experiments and adaptive decisions."""
import unittest

import numpy as np

from probe_bench import Rig
from probe_policy import Planner,train
from probe_world import calibrate,moves
from recovery_verify import key
from sense_world import SEEDS
from source_train import previous


class ProbePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = {s:Planner(train(calibrate(s)),previous(s)['table']) for s in SEEDS}

    def test_calibration_and_pair_involution(self):
        for seed,p in self.model.items():
            np.testing.assert_array_equal(p.ops,moves(seed))
            for i,j in enumerate(p.other):
                self.assertNotEqual(i,j)
                self.assertEqual(p.other[j],i)
                self.assertTrue(all(a==b for a,b in zip(p.table[i][:3],p.table[j][:3])))

    def test_order_is_essential(self):
        # World 11, row 255. All three one-step experiments agree.
        p = self.model[11]
        x = int(key(11)[1][0])
        menu = (7,4,1)
        for word in [(),(7,),(4,),(1,),(1,7)]:
            a,b,_ = p.predict_word(x,5,word)
            self.assertEqual(a,b)
        word,pred = p.design(x,5,menu,(0,1))
        self.assertEqual(word,(7,1))
        self.assertEqual(pred,(1,0,1))

    def test_closure_blocks_queries(self):
        def forbidden(*args):
            self.fail('No informative sequence exists')
        for seed,p in self.model.items():
            for x in range(8):
                gate = next(g for g in range(3,9) if p.table[x][g]!=p.table[p.other[x]][g])
                decision,path,live = p.investigate(x,gate,tuple(range(9)),(0,2),forbidden)
                self.assertEqual((decision,path,live),(-1,[],(0,2)))

    def test_two_stage_choice_and_independent_reset(self):
        seed = 11
        p,rig = self.model[seed],Rig(seed)
        for x in range(8):
            gate = next(g for g in range(3,9) if p.table[x][g]!=p.table[p.other[x]][g])
            histories = []
            for cause in range(3):
                def read(word,r):
                    value = rig.response(x,gate,word,cause)
                    return [1-value,value,value,1-value,value]
                decision,path,live = p.investigate(x,gate,tuple(range(12)),(0,1,2),read)
                self.assertEqual((decision,live),(cause,(cause,)))
                histories.append(path)
            self.assertEqual(len({path[0][0] for path in histories}),1)
            self.assertEqual(sorted(map(len,histories)),[1,2,2])
            later = [path[1][0] for path in histories if len(path)==2]
            self.assertEqual(*later)

    def test_ids_have_no_meaning(self):
        seed = 33
        p = self.model[seed]
        data = calibrate(seed)
        data['action'] = 11-data['action']
        q = Planner(train(data),p.table)
        for x in range(8):
            gate = next(g for g in range(3,9) if p.table[x][g]!=p.table[p.other[x]][g])
            for live in [(0,1),(0,2),(0,1,2)]:
                w,b = p.design(x,gate,tuple(range(12)),live)
                v,a = q.design(x,gate,tuple(reversed(range(12))),live)
                self.assertEqual((tuple(11-j for j in w),b),(v,a))

    def test_invalid_measurement(self):
        p = self.model[11]
        for bits in ([],[1,0],[1,2,0]):
            with self.assertRaises(ValueError):
                p.investigate(int(key(11)[1][0]),5,(7,4,1),(0,1),lambda w,r:bits)


if __name__=='__main__':
    unittest.main()
