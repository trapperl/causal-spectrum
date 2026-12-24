import unittest
from unittest.mock import patch

import numpy as np

import extend_inputs as grid
import reach_branch as branch
import reach_audit
import scope_core
import scope_coverage as s


class Coverage(unittest.TestCase):
    def test_equal_budget_and_commands(self):
        conditions = [s.training(5,(2,-1),k) for k in s.SOURCES]
        for x,y in conditions:
            self.assertEqual(x.shape,(32768,170))
            self.assertEqual(y.size,32768)
            np.testing.assert_equal(x[:,grid.CMD],conditions[0][0][:,grid.CMD])
            self.assertEqual(int(x[:,grid.CMD].sum()),16384)
        x,y = conditions[0]
        np.testing.assert_equal(x[4096:,grid.MIDDLE],y[:-4096])
        resets = conditions[2][0][:,grid.MIDDLE].reshape(8,-1)
        np.testing.assert_equal(resets[::2],resets[1::2])
        fresh = conditions[1][0][:,grid.MIDDLE].reshape(8,-1)
        self.assertEqual(len(np.unique(fresh,axis=0)),8)

    def test_both_commands_needed(self):
        x = np.zeros((8,170),'u1')
        with self.assertRaises(ValueError):
            scope_core.fit(x,np.zeros(8,'u1'),4)

    def test_graph_reindexing_and_no_oracle(self):
        v = (1,-3)
        x,y = s.training(7,v,'stream')
        query = grid._window(*grid._paired(grid._scenes(14,101003,1)))
        with patch.object(grid,'_reference',side_effect=AssertionError):
            graph = scope_core.fit(x,y,7)
            combined = branch.apply(graph,lambda j:query[:,j])
            for bit in (0,1):
                mask = x[:,grid.CMD]==bit
                part = branch.learn(x[mask],y[mask],7)
                cut = query[query[:,grid.CMD]==bit]
                np.testing.assert_equal(combined[query[:,grid.CMD]==bit],
                                        branch.apply(part,lambda j:cut[:,j]))
        if set(graph[1][:,0])<=set(grid._oracle(v)):
            record = dict(root=graph[0],nodes=graph[1].tolist())
            self.assertEqual(s.local_errors(graph,v),reach_audit.complete(record,v))

    def test_unrelated_inputs_exhausted_and_consistent(self):
        v = (1,2)
        # First graph outputs the irrelevant input. Every tuple can fail.
        self.assertEqual(s.local_errors((3,np.array([[1,0,1,2]])),v),486)
        # Asking twice for address 1 can only yield a constant 0 in this graph.
        repeated = (4,np.array([[1,0,1,2],[1,3,0,0]]))
        self.assertEqual(s.local_errors(repeated,v),s.local_errors((0,[]),v))

    def test_fit_identical_to_unmodified_099(self):
        x,y = s.training(11,(0,1),'paired')
        r,a = branch.learn(x[:8192],y[:8192],11)
        q,b = scope_core.fit(x[:8192],y[:8192],11,False)
        self.assertEqual(r,q)
        np.testing.assert_equal(a,b)
