import unittest
from unittest.mock import patch

import numpy as np
import scope_patches as p


class Patches(unittest.TestCase):
    def test_regions_and_conservation(self):
        field = p._field(63)
        self.assertEqual(set(np.unique(field)),{0,1,2})
        for axis in (0,1):
            self.assertTrue((np.roll(field,1,axis)!=field).any())
        for b in (0,1):
            x = p._scenes(5,4,7)
            y,_,_ = p._true(x,field,b)
            np.testing.assert_equal((x==1).sum((1,2)),(y==1).sum((1,2)))
            np.testing.assert_equal(x==2,y==2)

    def test_three_contenders_and_single_wrap(self):
        x = np.zeros((p.N,p.N),'u1')
        field = np.ones_like(x)
        field[-1,0],field[-1,2] = 2,0
        x[-1,:3] = 1
        y,count,_ = p._true(x,field,1)
        self.assertEqual(count[0,1],3)
        np.testing.assert_equal(x,y)
        x[-1,1:3] = 0
        y,_,_ = p._true(x,field,1)
        self.assertEqual(y[0,1],1)
        self.assertEqual(y[-1,0],0)
        links = p._infer(x[None],y[None])
        self.assertEqual(links[-1,0],2)

    def test_local_inference_only(self):
        rule = (3,np.array([[p.grid.MIDDLE,0,1,2]],'<u2'))
        start = p._scenes(9,6,1)[0]
        with patch.object(p,'_true',side_effect=AssertionError):
            path = p._forecast(rule,np.zeros((2,p.N,p.N),'u1'),start,[1,0])
        self.assertFalse(path.flags.writeable)
        self.assertTrue((path==start).all())

    def test_route_counts_target_and_current(self):
        field = p._field(10)
        x = p._scenes(9,7,3)
        idx = p._indices(field)
        features = p._features(x,idx,1)
        flags = np.zeros_like(x)
        for k,d in enumerate(p.D):
            flags += np.roll((x==1)&(field==k),(1,d),axis=(1,2))
        np.testing.assert_equal(features[0],np.minimum(flags,2).ravel())
        np.testing.assert_equal(features[2],np.minimum(flags,2).reshape(3,-1)[:,idx].ravel())

    def test_locked_path_order_and_counts(self):
        marks = []
        original,score = p._forecast,p._score
        def lock(*args):
            marks.append('lock')
            return original(*args)
        def reveal(*args):
            marks.append('score')
            return score(*args)
        with patch.object(p,'_forecast',side_effect=lock),patch.object(p,'_score',side_effect=reveal):
            w = p._trial(15400108)
        self.assertEqual(marks,['lock']*5+['score'])
        p._stats([w,w])
        w['counts'][0][2][0] = w['counts'][0][2][1]+1
        with self.assertRaises(ValueError):
            p._stats([w,w])
