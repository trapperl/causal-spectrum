"""097. Split, validation, transport and compiled-lookup tests."""
import unittest
from unittest.mock import patch

import numpy as np

import reach_prune as m


class Prune(unittest.TestCase):
    def test_two_matches_095(self):
        a,c = m.grid._paired(m.grid._scenes(128,33,4))
        self.assertTrue(np.array_equal(m._target(a,c,(2,1,2)),m.grid._reference(a,c,(2,1))))

    def test_path_block_and_wrap(self):
        a = np.zeros((4,64,64),'u1')
        a[:,0,60] = 1
        for k in range(1,4):
            a[k,0,(60+k*2)%64] = 2
        b = m._target(a,np.ones(4,'u1'),(0,2,3))
        self.assertEqual(b[0,0,2],1)
        self.assertEqual(b[0,0,60],0)
        np.testing.assert_array_equal(b[1:],a[1:])

    def test_compiler_roundtrip_and_guard(self):
        class Voter:
            def predict(self,q):
                return ((q[:,0]+q[:,m.grid.CMD]+2*q[:,9])%3).astype('u1')

        cols = [9,m.grid.CMD,0]
        blob = m._export(Voter(),cols)
        self.assertEqual(len(blob),4+18)
        query = np.random.default_rng(123).integers(3,size=(120,m.grid.CMD+1),dtype='u1')
        query[:,m.grid.CMD] %= 2
        np.testing.assert_array_equal(Voter().predict(query),m.predict(blob,query))
        with self.assertRaises(ValueError):
            m.predict(blob[:-1],query)
        query[0,m.grid.CMD] = 2
        with self.assertRaises(ValueError):
            m.predict(blob,query)

    def test_fit_uses_validation_shortest_tie(self):
        x = np.zeros((8192,m.grid.CMD+1),'u1')
        x[:,3] = np.arange(len(x))%3
        y = x[:,3].copy()
        with patch.object(m.lag_core.Experiment,'select',return_value=[3,4,5,6,7,8,9,10,11,12]):
            rec,*_ = m._fit(x,y,x[:100],y[:100],12,0)
        self.assertEqual(rec['selected'],[3])
        self.assertEqual(rec['validation_errors'],[0]*10)

    def test_scoring(self):
        a = np.zeros((2,64,64),'u1')
        a[:,0,0] = 1
        b = m._target(a,np.array([0,1],'u1'),(1,-2,1))
        self.assertEqual(m._counts(a,b,[b,a]),[[4,2,4,4,2,0,4,0]])

    def test_stats_synthetic_reject_bad_order_and_exposure(self):
        records = []
        for law in m.LAWS:
            cols = m._oracle(law)
            k = len(cols)
            records.append(dict(selected=cols,order=cols+list(range(10-k)),
                                voter_bytes=[100]*10,validation_errors=[100]*(k-1)+[0]*(11-k),
                                export_bytes=[1+k+m._size(cols),39377],
                                counts=[[2,1]+[2,2,1]*3+[0,2,0]]*3))
        dec = m._stats(records,3,1)['decision']
        self.assertTrue(dec['recovery'])
        self.assertFalse(dec['exposure'])
        self.assertFalse(dec['passed'])
        records[0]['order'][0] = 12
        with self.assertRaises(ValueError):
            m._stats(records,3,1)
