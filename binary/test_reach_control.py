import unittest
from unittest.mock import patch

import numpy as np

import reach_control as c


class Control(unittest.TestCase):
    def test_menu_and_plan_index(self):
        plans = c._plans()
        self.assertEqual(len(np.unique(plans,axis=0)),64)
        np.testing.assert_equal(1-plans,plans[::-1])
        np.testing.assert_equal(plans[:,::2],plans[:,1::2])
        initial = c.world._scenes(32,7,1)
        goals = np.arange(8)
        def physics(x,cmd):
            return c.world._reference(x,cmd,(2,1))
        end,scores,greedy = c._tree(initial,goals,physics)
        brute = np.repeat(initial,c.PLANS,axis=0)
        for cmd in plans.T:
            brute = physics(brute,cmd)
        np.testing.assert_equal(end,brute)
        for j in range(c.GOALS):
            np.testing.assert_equal(scores[:,j],(end[:,:8,j*8:j*8+8]==1).sum((1,2)))
            state = initial
            bits = []
            for _ in range(c.DEPTH):
                children = np.repeat(state,2,axis=0)
                for _ in range(c.HOLD):
                    children = physics(children,np.array([0,1],'u1'))
                bit = int(c._rewards(children,goals)[:,j].argmax())
                state = children[bit:bit+1]
                bits.extend([bit]*c.HOLD)
            np.testing.assert_equal(plans[greedy[j]],bits)

    def test_decision_before_truth(self):
        dummy = 1,np.empty((0,4),'u2')
        with patch.object(c.world,'_reference',side_effect=AssertionError):
            start = c.world._scenes(3,6,1)
            paths,end,scores,choices = c._lock(dict(eight=dummy),start,np.arange(c.GOALS),
                                                np.zeros((2,2),'u1'))
        for a in [paths['eight'],end,scores,*choices.values()]:
            self.assertFalse(a.flags.writeable)
        self.assertTrue((choices['eight']==0).all())

    def test_observations_form_one_path(self):
        x,y = c._observe(8,(1,3))
        np.testing.assert_equal(x[4096:,c.world.MIDDLE],y[:-4096])
        commands = x[::4096,c.world.CMD]
        np.testing.assert_equal(commands[::2],1-commands[1::2])

    def test_tampered_choice(self):
        r = c._case(15300100,0)
        c._scores(r)
        r['choices']['eight'][0] ^= 1
        with self.assertRaises(ValueError):
            c._scores(r)

    def test_no_extra_training_labels(self):
        x,y = c._observe(8,(0,1))
        old = c._fit(x,y,9)['two']
        y[8192:] = (y[8192:]+1)%3
        new = c._fit(x,y,9)['two']
        self.assertEqual(old[0],new[0])
        np.testing.assert_equal(old[1],new[1])
