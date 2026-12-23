"""Check the new spreadsheet families independent of the evaluator."""
from itertools import combinations
import unittest

import numpy as np

import bound_world
from bound_bank import library
from sheet_world import ROWS
from trust_world import _pool, groups, make


class TrustWorldTests(unittest.TestCase):
    def test_disjoint_holdouts_and_operation_definitions(self):
        bank, n = library()
        old = bank[:n].astype(np.int16)
        formulas = dict(wrap_add=[(old+x) % 4 for x in ROWS.T],
                        product_mean=[(old*x) // 3 for x in ROWS.T],
                        distance=[(old-x) % 4 for x in ROWS.T],
                        median=[np.clip(old, np.minimum(x, y), np.maximum(x, y))
                                for x, y in combinations(ROWS.T, 2)])
        excluded = set(map(bytes, bank))
        for x in ROWS.T:
            excluded.update(map(bytes, ((old+x)//2).astype(np.uint8)))
        extra = set()
        for name, pool in _pool().items():
            values = set(map(bytes, pool))
            self.assertEqual(len(values), len(pool))
            self.assertGreater(len(values), 3000)
            self.assertTrue(values <= set(map(bytes, np.vstack(formulas[name]).astype(np.uint8))))
            self.assertTrue(excluded.isdisjoint(values))
            self.assertTrue(extra.isdisjoint(values))
            extra.update(values)
        # Independent of the half-index filter, enumerate every possible
        # one-row edit of any original table and verify none was admitted.
        for row in map(bytes, bank[:n]):
            for i, current in enumerate(row):
                for new in range(4):
                    if new != current:
                        self.assertNotIn(row[:i]+bytes([new])+row[i+1:], extra)

    def test_group_alignment_and_visibility(self):
        legacy = bound_world.GROUPS
        train = tuple(k for k in legacy if k != 'unseen') + ('wrap_add','product_mean')
        self.assertEqual(groups('train'), train)
        self.assertEqual(groups('dev'), train)
        self.assertEqual(groups('test'), legacy + ('median','distance'))
        n = 256
        ref = bound_world.make(712002, n)
        for phase in ('train','dev','test'):
            names = groups(phase)
            w = make(712002, n, phase)
            self.assertEqual(set(w), set(ref))
            for key in ref:
                self.assertEqual(w[key].dtype, ref[key].dtype)
                self.assertEqual(w[key].shape, (len(names)*n, ref[key].shape[1]))
                for i, g in enumerate(names[:-2]):
                    j = legacy.index(g)
                    np.testing.assert_array_equal(w[key][i*n:(i+1)*n], ref[key][j*n:(j+1)*n])
            self.assertFalse(np.shares_memory(w['truth'],w['observed']))
            np.testing.assert_array_equal(w['truth'][-2*n:], w['observed'][-2*n:])
            for i in (-2,-1):
                sample = w['truth'][i*n:][:n]
                self.assertTrue(set(map(bytes,sample)) <= set(map(bytes,_pool()[names[i]])))
            self.assertTrue((w['available'].sum(1)==48).all())
            self.assertTrue(np.take_along_axis(w['available'],w['demos'],axis=1).all())
            self.assertTrue((np.diff(np.sort(w['demos'],axis=1),axis=1)>0).all())
            self.assertTrue((np.sort(w['order'],axis=1)==np.arange(64)).all())

    def test_repeatability_and_rejections(self):
        a,b = make(15, 2, 'test'),make(15, 2, 'test')
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
            self.assertFalse(np.shares_memory(a[key],b[key]))
        for args in ((1,1,'other'),(0,0,'train'),(-1,1,'dev')):
            with self.assertRaises(ValueError):
                make(*args)


if __name__ == '__main__':
    unittest.main()
