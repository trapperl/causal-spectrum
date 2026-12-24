"""Drifting rules on small fixtures, with no reserved scoring worlds."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import scope_drift as d


class Drift(unittest.TestCase):
    def test_permutation_and_conservation(self):
        speed, field = d._draw(43)
        start = d._public(43)[0]
        expected = start.copy()
        for row,col in zip(*np.where(start==1),strict=True):
            dest = (row+1)%64,(col+int(field[0,row]))%64
            if start[dest]==0:
                expected[row,col],expected[dest] = 0,1
        actual,moves = d._reference(start,field[0])
        np.testing.assert_equal(actual,expected)
        self.assertEqual(int((start!=actual).sum()),2*int(moves.sum()))
        self.assertEqual(int((start==1).sum()),int((actual==1).sum()))
        self.assertNotEqual(speed,0)

    def test_each_speed_and_signed_routing(self):
        field = d._draw(15)[1]
        start,cmds,_,_ = d._public(15)
        for velocity in d.SPEEDS:
            samples = d._watch(start,cmds,velocity,field)
            v,found,_ = d.infer(samples,cmds)
            self.assertEqual(v,velocity)
            np.testing.assert_equal(found,field)

    def test_link_orientation_across_edges(self):
        rows = np.arange(64)[:,None]
        cols = np.arange(64)[None,:]
        board = rows*64+cols
        dx = np.arange(64)%3-1
        src,dst = d._links(board,dx)
        for y in range(64):
            for x in (0,1,63):
                self.assertEqual(dst[y,x],board[(y+1)%64,(x+dx[y])%64])
                self.assertEqual(src[y,x],board[y-1,(x-dx[y-1])%64])

    def test_no_reference_in_forecast(self):
        speed,field = d._draw(12)
        start,actions,test,commands = d._public(12)
        seen = d._watch(start,actions,speed,field)
        with patch.object(d,'_reference',side_effect=AssertionError), \
             patch.object(d,'_draw',side_effect=AssertionError):
            model,learned,v,_ = d._fit(seen,actions,12)
            paths = d._lock(model,test,commands,learned,v)
        self.assertEqual(set(paths),set(d.METHODS[:-1]))
        for path in paths.values():
            self.assertFalse(path.flags.writeable)
            self.assertEqual(path.shape,(65,2,64,64))

    def test_one_crossing_requires_both_endpoints(self):
        _,_,start,cmds = d._public(41)
        speed,field = d._draw(41)
        truth,moving,dx = d._reveal(start,cmds,field,speed)
        crossing = moving & (dx!=np.roll(dx,-1,axis=2))[...,None]
        t,b,y,x = np.argwhere(crossing)[0]
        correct = d._measure(truth,moving,dx,truth)['counts']
        self.assertTrue(all(a==n and a>0 for a,n in correct))
        for j,i in ((y,x),((y+1)%64,(x+int(dx[t,b,y]))%64)):
            for time in (t,t+1):
                pred = truth.copy()
                pred[time,b,j,i] = 2
                record = d._measure(truth,moving,dx,pred)
                self.assertLess(record['counts'][0][0],correct[0][0])

    def test_replay_checks_evidence_even_if_rehashed(self):
        r = d.run(15400109,pilot=True)
        tampered = copy.deepcopy(r)
        tampered['worlds'][0]['results']['drift']['counts'][0][0] -= 1
        tampered['digest'] = d.shared_run.digest(tampered['worlds'])
        with self.assertRaises(ValueError):
            d.verify(tampered)
