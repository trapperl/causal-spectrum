"""Test the two-material simulator and forecast/scoring separation."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import scope_traffic as t


class Traffic(TestCase):
    def test_reference_and_conservation(self):
        vectors,start,_,test,_ = t._draw(31,0)
        for cmd in (0,1):
            sign = cmd*2-1
            ref = test[0].copy()
            proposals = {}
            for y,x in np.argwhere(ref>0):
                dy,dx = vectors[ref[y,x]-1]
                target = (y+sign*dy)%64,(x+sign*dx)%64
                if not ref[target]:
                    proposals.setdefault(target,[]).append((y,x))
            for dest,origins in proposals.items():
                if len(origins)==1:
                    ref[dest] = ref[origins[0]]
                    ref[origins[0]] = 0
            obs = t._step(test,np.array([cmd,cmd]),vectors)
            np.testing.assert_equal(obs[0],ref)
            np.testing.assert_equal(np.bincount(ref.ravel()),np.bincount(test[0].ravel()))

    def test_contested_requires_both_origins(self):
        x = np.zeros((1,8,8),'u1')
        x[0,0,7] = 1
        x[0,7,0] = 2
        cmd = np.ones(1,'u1')
        v = ((0,1),(1,0))
        np.testing.assert_equal(t._step(x,cmd,v),x)
        ok = np.ones_like(x,dtype=bool)
        self.assertEqual(t._events(x,cmd,v,ok)[1],[1,1])
        for y,z in ((0,7),(7,0),(0,0)):
            bad = ok.copy()
            bad[0,y,z] = False
            self.assertEqual(t._events(x,cmd,v,bad)[1],[1,0])

    def test_foreign_blocker_moves_away(self):
        x = np.zeros((1,8,8),'u1')
        x[0,0,:2] = [1,2]
        cmd = np.ones(1,'u1')
        v = ((0,1),(1,0))
        out = t._step(x,cmd,v)
        self.assertEqual(out[0,0,0],1)
        self.assertEqual(out[0,0,1],0)
        self.assertEqual(out[0,1,1],2)
        self.assertEqual(t._events(x,cmd,v,x==x),[[1,1],[0,0],[1,1]])

    def test_one_stream_budgets_and_lock(self):
        v,start,seq,test,cmd = t._draw(50,0)
        x,y = t._stream(start,seq,v)
        np.testing.assert_equal(x[4096:,t.grid.MIDDLE],y[:-4096])
        np.testing.assert_equal(seq[::2],1-seq[1::2])
        fake = (3,np.array([[t.grid.MIDDLE,0,1,2]],dtype='<u2'))
        with patch.object(t,'_step',side_effect=AssertionError), \
             patch.object(t.scope_state,'fit',return_value=fake) as fit:
            paths,_ = t._lock(x,y,50,test,cmd)
        self.assertEqual([len(p.args[1]) for p in fit.call_args_list],[8*4096,32*4096,8*4096])
        for p in paths.values():
            self.assertFalse(p.flags.writeable)
            np.testing.assert_equal(p[0],test)

    def test_inconsistent_interactions_rejected(self):
        def record():
            return dict(hit=300,union=300,errors=[0,0],
                        events=[[200,200],[120,120],[50,50]],nbytes=42)
        row = dict(models={k:record() for k in t.METHODS},active=300)
        result = t._stats([row,row])
        self.assertEqual(result['scores']['both8']['contest'],1)
        self.assertFalse(result['decision']['control'])
        row['models']['free8']['events'][1][0] += 1
        with self.assertRaises(ValueError):
            t._stats([row,row])
