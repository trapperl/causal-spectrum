import copy
import unittest
from unittest.mock import patch

import numpy as np

import reach_branch as b


class Branch(unittest.TestCase):
    def test_decision_groups_no_unused_constant(self):
        x = np.zeros((120,b.WIDTH),'u1')
        x[:,51] = np.arange(len(x))%3
        y = (x[:,51]!=1).astype('u1')
        rule = b.learn(x,y,27)
        self.assertEqual(rule[1].tolist(),[[51,1,0,1]])
        np.testing.assert_equal(b.apply(rule,lambda j:x[:,j]),y)

    def test_no_feature_distinguishes_majority(self):
        x = np.ones((4,b.WIDTH),'u1')
        y = np.array([0,2,2,2],'u1')
        for group in (True,False):
            root,nodes = b.learn(x,y,3,group)
            self.assertEqual(root,2)
            self.assertEqual(len(nodes),0)

    def test_roll_and_raw_window_equivalence(self):
        scene = b.world._scenes(22,7,1)
        x,y = b.observations(scene,[0,1],(2,-2),False)
        test = b.world._scenes(23,7,2)
        cmd = np.arange(2,dtype='u1')
        query = b.world._window(test,cmd)
        for group in (True,False):
            rule = b.learn(x,y,23,group)
            fast = b.step(rule,test,cmd)
            direct = b.apply(rule,lambda j:query[:,j])
            np.testing.assert_equal(fast.ravel(),direct)

    def test_calibration_is_consecutive(self):
        frame = b.world._scenes(34,7,1)
        a,y = b.observations(frame,[1,0],(0,3),False)
        self.assertFalse(np.array_equal(y[:4096],frame.ravel()))
        np.testing.assert_equal(a[4096:,b.world.MIDDLE],y[:4096])
        a,y = b.observations(frame,[1,0],(0,3),True)
        np.testing.assert_equal(a[4096:,b.world.MIDDLE],frame.ravel())

    def test_lock_has_no_simulator(self):
        scene = b.world._scenes(120,7,1)
        x,y = b.observations(scene,[0,1],(2,-1),True)
        commands = np.arange(2,dtype='u1')[:,None]
        with patch.object(b.world,'_reference',side_effect=AssertionError):
            paths,records = b._lock(x,y,132,scene,commands)
        for name in b.METHODS:
            self.assertFalse(paths[name].flags.writeable)
            self.assertEqual(records[name]['path_sha256'],b.world._hash(paths[name]))

    def test_invalid_counts_rejected(self):
        bad = dict(active=10,pair=dict(grouped=dict(hit=11,union=10)))
        with self.assertRaises(ValueError):
            b._stats([bad,copy.deepcopy(bad)])
