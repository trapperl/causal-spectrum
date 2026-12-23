"""Check that stored behaviors are immutable, reusable and chosen by observation."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from discovery_equiv import difference
from discovery_policy import output
from logic_rules import load
from reuse_bank import DEFAULT
from reuse_policy import Library,combine,check
from reuse_route import select


class ReusePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = load(DEFAULT)
        cls.library = Library(cls.bank)

    def test_gate_mapping(self):
        lib = self.library
        self.assertEqual((self.bank['n'],len(self.bank['entries']),len(lib.rules)),(569,139,49))
        self.assertEqual(len(lib.specs),11860)
        for i in (0,1,43,99,100,125,187,903,4310,11859):
            rule = lib.materialize(i)
            self.assertEqual([output(rule,w) for w in lib.pool],lib.table[i].tolist())

    def test_all_truth_tables(self):
        a,b = self.library.rules[:2]
        for gate in range(16):
            rule = combine(a,b,gate)
            for w in product(range(3),repeat=3):
                x,y = output(a,w),output(b,w)
                self.assertEqual(output(rule,w),(gate>>(2*x+y))&1)

    def test_ties_and_no_rule_mutation(self):
        lib = self.library
        previous = deepcopy(lib.rules)
        order = np.arange(len(lib.pool))
        target = lib.materialize(1137)
        seen = set()
        def ask(w):
            self.assertNotIn(w,seen)
            seen.add(w)
            return output(target,w)
        fit = lib.choose(ask,order)
        self.assertEqual(len(seen),24)
        self.assertEqual(fit['training_errors'],0)
        self.assertEqual(previous,lib.rules)
        self.assertEqual(check(fit['rule'],fit['queries']),0)
        fresh = lib.choose(lambda w:output(lib.rules[0],w),order)
        self.assertIsNone(difference(fresh['rule'],lib.rules[0]))

    def test_cutoff_from_outcomes_and_conservative_ties(self):
        rows = [(0,100,0),(1,78,7),(5,3,70)]
        limit,scores = select(rows)
        self.assertEqual(limit,1)
        self.assertEqual(max(scores),248)
        self.assertEqual(select([(3,6,6)])[0],-1)


if __name__=='__main__':
    unittest.main()
