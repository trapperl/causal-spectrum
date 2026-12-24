import unittest
from unittest.mock import patch

import numpy as np

import scope_bands as b


class Bands(unittest.TestCase):
    def test_layout_and_conservation(self):
        field = b._layout(4)
        self.assertEqual(set(field),{-1,0,1})
        self.assertEqual((field!=np.roll(field,1)).sum(),12)
        old = b.grid._scenes(34,49,2)
        new,_ = b._truth(old,np.array([0,1],'u1'),field)
        np.testing.assert_equal(old==2,new==2)
        np.testing.assert_equal((old==1).sum((1,2)),(new==1).sum((1,2)))

    def test_entry_uses_departure_rule(self):
        layout = np.zeros(64,int)
        layout[-1] = 1
        x = np.zeros((1,64,64),'u1')
        x[0,-1,-1] = 1
        cmd = np.ones(1,'u1')
        y,moves = b._truth(x,cmd,layout)
        self.assertEqual(y[0,0,0],1)
        self.assertTrue(moves[2][0,-1,-1])
        z,_ = b._truth(y,cmd,layout)
        self.assertEqual(z[0,1,0],1)

    def test_fit_and_inference_need_no_hidden_fields(self):
        x,y = b._train(8,b._layout(8))
        with patch.object(b,'_layout',side_effect=AssertionError),patch.object(
                b,'_truth',side_effect=AssertionError),patch.object(b,'_known',side_effect=AssertionError):
            models = b._fit(x,y,8)
            test = b.grid._scenes(42,672,2)
            cmd = np.array([0,1],'u1')
            paths = b._lock(models,test,cmd[None])
            for k,(rule,route) in models.items():
                self.assertFalse(paths[k].flags.writeable)
                query = b._features(b.grid._window(test,cmd),route)
                slow = b.graph.apply(rule,lambda j:query[:,j])
                np.testing.assert_equal(slow,paths[k][1].ravel())

    def test_rank_agreement(self):
        x,y = b._train(19,b._layout(19))
        group = ((np.arange(len(x))//64%64==22)&(x[:,84]==1)&(x[:,-1]==0))
        scores = [b.lag_core._quality(col.astype('i8'),y[group],3,3)
                  for col in x[group,:-1].T]
        self.assertEqual(b._choose(b._counts(x,y))[0,1,22],np.argmax(scores))

    def test_tamper(self):
        r = b.run(15400106,pilot=True)
        b.verify(r)
        r['summary']['local']['exact_paths'] = -1
        with self.assertRaises(ValueError):
            b.verify(r)
