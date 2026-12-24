"""CPU checks for whole-board input discovery and transfer."""
import unittest
from unittest.mock import patch
import numpy as np

import reach_field as f


class Field(unittest.TestCase):
    def test_entire_board_including_wrap_and_command(self):
        x,cmd = f.hop._paired(f.hop._scenes(41,96001,2))
        rows,a = f._samples(41,0,x,cmd)
        self.assertEqual(a.shape,(8192,4097))
        self.assertEqual(len(set(f.FIELD)),4097)
        self.assertTrue(np.array_equal(a[::2,:-1],a[1::2,:-1]))
        self.assertEqual(len(f.WINDOW),170)
        for j in [0,1,31,32,64,65,2090,4094,4095,4096]:
            np.testing.assert_array_equal(a[:,j],f._read(x,cmd,f.FIELD[j]).ravel()[rows])

    def test_twin_interventions_have_no_nearby_cues(self):
        boards,_ = f._worlds(51,3,128,2)
        for stride in f.VECTORS:
            self.assertFalse(set(f._oracle(stride)[2:]) & set(f.WINDOW))
            twins,cmd = f._probes(boards,stride)
            delta = twins[::2]!=twins[1::2]
            self.assertFalse(delta[:,58:71,58:71].any())
            self.assertTrue((delta.sum((1,2))==1).all())
            self.assertTrue((cmd[::2]==cmd[1::2]).all())
            truth = f.hop._reference(twins,cmd,stride)[:,64,64]
            np.testing.assert_array_equal(truth,np.tile([0,1],12))

    def test_cache_matches_direct_prefix_voting_after_resize(self):
        ex = f.lag_core.Experiment('cpu')
        x = np.random.default_rng(7).integers(3,size=(1000,4),dtype='u1')
        positions = [(0,0),(-32,23),None,(19,31)]
        model = ex.fit('check',x,x[:,1],f.lag_sand._groups(list(range(4))),3)
        rule = positions,f._compile(model,4)
        for side in (64,128):
            boards,commands = f._worlds(61,2,side,1)
            q = np.column_stack([f._read(boards,commands[0],p).ravel() for p in positions])
            np.testing.assert_array_equal(f._step(rule,boards,commands[0]).ravel(),model.predict(q))

    def test_forecaster_uses_only_its_own_predictions(self):
        x,cmd = f._worlds(71,2,96,4)
        rules = {k:([(0,0)],np.array([1,0,2],'u1')) for k in f.METHODS}
        queries = f._probes(x,f.VECTORS[0])
        with patch.object(f.hop,'_reference',side_effect=AssertionError):
            pred = f._lock(rules,x,cmd,queries)
        for pair,twins,path in pred.values():
            self.assertFalse(any(a.flags.writeable for a in (pair,twins,path)))
            np.testing.assert_array_equal(path[2],x)
            self.assertTrue((path[1]!=x).any())

    def test_terminal_requires_two_correct_endpoints(self):
        x,cmd = f._worlds(81,2,96,4)
        stride = f.VECTORS[2]
        probes = f._probes(x,stride)
        step = lambda frame,act: f.hop._reference(frame,act,stride)
        path = f._roll(step,x,cmd)
        guesses = {k:(step(*f.hop._paired(x)),step(*probes)[:,48,48],path.copy())
                   for k in f.METHODS}
        guesses['window'][2][-2] = path[-1]
        rows = np.array(f._score(stride,x,cmd,probes,guesses)['counts'])
        np.testing.assert_array_equal(rows[:,7],rows[:,2])
        self.assertTrue((rows[:,14]==0).all())
        np.testing.assert_array_equal(rows[:,15],rows[:,2])


if __name__=='__main__':
    unittest.main()
