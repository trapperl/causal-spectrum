"""Reference checks for the optional larger-bank search. Uses only smoke seed 90."""
import unittest

import numpy as np

from logic_rules import load
from reuse_bank import DEFAULT
from reuse_policy import Library
from reuse_scale import data, evaluate, responses, winners, PROBES


class ScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = Library(load(DEFAULT))
        cls.words,cls.labels = data(90,40)
        cls.table = responses(cls.library.rules,cls.words)

    def test_agrees_with_small_search(self):
        lib = self.library
        np.testing.assert_array_equal(responses(lib.rules,lib.pool),lib.table)

    def test_no_validation_leak(self):
        self.assertEqual(len(set(self.words)),2*PROBES)
        a = evaluate(self.table,self.labels,None,False)
        labels = self.labels.copy()
        labels[:,PROBES:] ^= 1
        b = evaluate(self.table,labels,None,False)
        self.assertEqual(a['fit_errors'],b['fit_errors'])
        self.assertEqual(a['fresh_errors']+b['fresh_errors'],len(labels)*PROBES)

    def test_all_signed_products_and_ties(self):
        x = self.table[:,:PROBES]
        y = self.labels[:,:PROBES]
        actual = np.concatenate(list(winners(x,y,None)))
        expected = [np.count_nonzero(x!=t,axis=1).argmin() for t in y]
        np.testing.assert_array_equal(actual,expected)


if __name__=='__main__':
    unittest.main()
