"""Budget, generalization and isolation checks for cold-start induction."""
from itertools import product
import unittest

from discovery_equiv import difference
from discovery_policy import output
from reuse_cold import cold


class ColdTests(unittest.TestCase):
    def test_cache_and_budget(self):
        def ask(word):
            self.assertIsInstance(word,tuple)
            self.assertNotIn(word,seen)
            self.assertTrue(set(word)<={0,1,2})
            self.assertLess(len(seen),budget)
            seen.add(word)
            return int((2*word.count(0)+word.count(2))%5==2)
        for budget in (1,4,7,12,24,25,512):
            seen = set()
            machine,n = cold(ask,budget)
            self.assertEqual(n,budget)
            self.assertEqual(n,len(seen))
            self.assertIn((),seen)
            # A budget ending midway through a split still returns a valid model.
            self.assertIsNone(difference(machine,machine))

    def test_breadth_first_on_constant(self):
        seen = []
        def ask(word):
            seen.append(word)
            return 1
        machine,n = cold(ask,24)
        expected = [w for i in range(4) for w in product(range(3),repeat=i)]
        self.assertEqual(seen,expected[:n])
        self.assertEqual(machine,dict(next=[[0,0,0]],out=[1]))

    def test_24_probes_recover_hidden_cycle(self):
        target = dict(next=[[(s+a+1)%3 for a in range(3)] for s in range(3)],
                      out=[0,0,1])
        machine,n = cold(lambda w:output(target,w),24)
        self.assertEqual(n,24)
        self.assertIsNone(difference(machine,target))

    def test_512_probes_can_exceed_previous_eight_state_cap(self):
        target = dict(next=[[(s+a+1)%11 for a in range(3)] for s in range(11)],
                      out=[0]*10+[1])
        short,s = cold(lambda w:output(target,w),24)
        full,f = cold(lambda w:output(target,w),512)
        self.assertEqual((s,f),(24,512))
        self.assertIsNotNone(difference(short,target))
        self.assertEqual(len(full['out']),11)
        self.assertIsNone(difference(full,target))

    def test_bad_input_and_callback_error(self):
        for budget in (-1,0,True):
            with self.assertRaises(ValueError):
                cold(lambda w:1,budget)
        with self.assertRaises(ValueError):
            cold(lambda w:2,24)
        def failed(word):
            raise RuntimeError('broken observer')
        with self.assertRaisesRegex(RuntimeError,'broken observer'):
            cold(failed,24)


if __name__=='__main__':
    unittest.main()
