"""Independent checks of deferred decisions and paired first-guess outcomes."""
from itertools import product
import json
import unittest

import numpy as np

from defer_metrics import merge, score


class DeferredMetricTests(unittest.TestCase):
    def test_manual_counts(self):
        values = score([0,1,2,3,4,5],[0,0,2,2,4,0],[0,0,1,3,-1,-1],
                       [0,0,1,3,-1,-1],[True]*4+[False]*2,steps=3)
        self.assertEqual(values['total'],dict(
            n=6,first_correct=3,initial_answered=2,initial_correct=1,
            deferred=4,deferred_first_right=2,delayed_answered=2,
            delayed_correct=1,pending=2,pending_first_right=1,correct=2,
            wrong=2,caught=1,overturned=1,delay_ticks=10,
            decisions=[2,1,0,1],successes=[1,0,0,1]))
        self.assertEqual(values['returning']['delay_ticks'],4)
        self.assertEqual(values['echo']['overturned'],0)
        self.assertEqual(values['echo']['decisions'],[0]*4)
        self.assertEqual(json.loads(json.dumps(values)),values)

    def test_exhaustive_pairs(self):
        cases = [(y,first,a,t,flag) for y,first,t,flag in
                 product((0,7),(0,7),(-1,0,1,2),(False,True))
                 for a in ((-1,) if t<0 else (0,7))]
        full = score(*zip(*cases),steps=2)
        joined = {}
        for y,f,a,t,flag in cases:
            part = score([y],[f],[a],[t],[flag],steps=2)
            r = part['total']
            self.assertEqual(r['delay_ticks'],2 if t<0 else t)
            self.assertEqual(r['first_correct']-r['pending_first_right']
                             +r['caught']-r['overturned'],r['correct'])
            self.assertEqual(r['deferred'],int(t!=0))
            self.assertEqual(r['wrong'],int(a not in (-1,y)))
            self.assertEqual(r['successes'],[int(t==k and y==a) for k in range(3)])
            self.assertEqual(part['echo' if flag else 'returning']['n'],0)
            merge(joined,part)
        self.assertEqual(joined,full)
        doubled = {}
        merge(doubled,full)
        doubled['total']['decisions'][0] = -5
        self.assertGreater(full['total']['decisions'][0],0)
        with self.assertRaises(ValueError):
            merge(joined,score(*zip(*cases),steps=3))
        self.assertEqual(joined,full)

    def test_invalid_inputs(self):
        base = [[0],[1],[7],[0],[True]]
        for col,bad in [(0,[8]), (1,[-1]), (2,[-1]), (3,[-1]), (3,[25]),
                        (3,[0.5]), (0,[[1]]), (1,[1,2]), (4,[1]), (0,[True])]:
            args = base.copy()
            args[col] = bad
            with self.assertRaises(ValueError):
                score(*args)
        for invalid in (-1,0.5,True):
            with self.assertRaises(ValueError):
                score(*base,steps=invalid)
        unsigned = [np.array(v,dtype=np.uint8) for v in base[:4]]
        self.assertEqual(score(*unsigned,[True],steps=0)['echo']['successes'],[0])


if __name__=='__main__':
    unittest.main()
