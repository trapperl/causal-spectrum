import unittest
from unittest.mock import patch
import numpy as np

import scope_state as state


class PresentCell(unittest.TestCase):
    def test_control_routes(self):
        x,y = state.stream._observe(113,(2,-1))
        for k in ('free','command'):
            original = state.scope_core.fit(x,y,113,k=='command')
            trial = state.fit(x,y,113,k)
            self.assertEqual(trial[0],original[0])
            np.testing.assert_equal(trial[1],original[1])

    def test_graph_reindexing(self):
        x,y = state.stream._observe(24,(3,1))
        grid = state.grid
        query = grid._window(*grid._paired(grid._scenes(18,7,1)))
        for mode in ('both','state'):
            graph = state.fit(x,y,24,mode)
            pred = state.branch.apply(graph,lambda j:query[:,j])
            def group(a):
                return a[:,grid.MIDDLE]+(3*a[:,grid.CMD] if mode=='both' else 0)
            for part in np.unique(group(x)):
                take = group(x)==part
                sub = state.branch.learn(x[take],y[take],24)
                test = group(query)==part
                expected = state.branch.apply(sub,lambda j:query[test,j])
                self.assertTrue(np.all(pred[test]==expected))

    def test_missing_symbol_falls_back_to_majority(self):
        x = np.zeros((16,170),'u1')
        x[:8,-1] = 1
        y = 1-x[:,-1]
        graph = state.fit(x,y,18)
        x[:,state.grid.MIDDLE] = 2
        np.testing.assert_equal(state.branch.apply(graph,lambda j:x[:,j]),y)

    def test_no_rule_in_fit(self):
        x,y = state.stream._observe(8,(0,2))
        with patch.object(state.grid,'_reference',side_effect=AssertionError), \
             patch.object(state.grid,'_oracle',side_effect=AssertionError):
            root,nodes = state.fit(x,y,8)
            self.assertEqual(nodes[root-3,0],state.grid.CMD)
