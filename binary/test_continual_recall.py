"""092. No cues, pre-update ranking, return timing, independent slot history."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import continual_recall as r
import lag_core


class Recall(unittest.TestCase):
    def test_schedule_and_command_balance(self):
        laws,seg = r._laws(981,24,8)
        for i in range(24):
            lengths = np.bincount(seg[:,i])
            self.assertEqual(sorted(lengths),[6,7,7,8,8,8,9,9,10])
            starts = np.r_[0,lengths.cumsum()[:-1]]
            codes = laws[starts,i]
            self.assertEqual(set(codes[::2]),{0,1,2})
            self.assertEqual(set(codes[1:4:2]),{3,4})
            np.testing.assert_array_equal(codes[1:4:2],codes[5::2])
            np.testing.assert_array_equal(np.repeat(codes,lengths),laws[:,i])
        x,_,cmd = r._public(981,24,72)
        self.assertTrue((cmd[::2]+cmd[1::2]==1).all())
        self.assertEqual(len({a.tobytes() for a in x}),24)
        self.assertGreater(len(np.unique(seg,axis=1).T),1)

    def test_new_laws_distinct_and_conservative(self):
        x = np.zeros((2,9,9),'u1')
        x[:,[0,-1]] = 2
        x[:,:,[0,-1]] = 2
        x[:,4,4] = 1
        x[:,6,3:6] = 1
        cmd = np.array([0,1],'u1')
        lateral = r._lateral(x,cmd)
        self.assertEqual((lateral[0,4,3],lateral[1,4,5]),(1,1))
        self.assertTrue((lateral[:,6,4]==1).all())
        other = r._reference(x,cmd,np.array([3,3]))
        self.assertEqual((other[0,5,3],other[1,5,5]),(1,1))
        for y in (lateral,other):
            np.testing.assert_array_equal(y==2,x==2)
            np.testing.assert_array_equal((y==1).sum((1,2)),(x==1).sum((1,2)))
            for k in range(3):
                self.assertFalse(np.array_equal(y,r.hidden._step(x,cmd,k)))

    def test_probe_ranks_previous_options_without_writing(self):
        x = np.zeros((2,9,9),'u1')
        options = np.stack([x+1,x+2,x+1,x,x+255],axis=1)
        options[:,3,:2] = 2  # ignored rim and rain
        seen = x.copy()
        seen[1] = 1
        next_options = np.stack([x+2,x+2,x+1,x+1,x+255],axis=1)
        def predict(frame,command):
            self.assertIs(frame,x)
            return x,SimpleNamespace(options=next_options)
        forecast = r._retained(SimpleNamespace(predict=predict),
                               SimpleNamespace(options=options),seen,x,np.zeros(2))
        # Second stream ties. Lowest code wins.
        np.testing.assert_array_equal(forecast,np.stack([x[0]+1,x[1]+2]))
        self.assertFalse(forecast.flags.writeable)

    def test_motion_excludes_edits_and_counts_spurious_motion(self):
        x = np.zeros((2,9,9),'u1')
        pred = x.copy()
        pred[:,:2] = 1
        pred[:,:,0] = 1
        pred[:,3,3:5] = 1
        truth = x.copy()
        truth[:,3:5,4] = 1
        hit,union = r._motion(r.flow._inside(x!=truth),pred,truth)
        np.testing.assert_array_equal(hit,[1,1])
        np.testing.assert_array_equal(union,[3,3])

    def test_grain_union_wrong_direction_is_a_miss(self):
        x = np.zeros((2,9,9),'u1')
        truth = x.copy()
        truth[:,4,4] = 1
        pred = x.copy()
        pred[:,4,4] = 2
        hit,union = r._motion(r.flow._inside(x!=truth),pred,truth)
        np.testing.assert_array_equal(hit,[0,0])
        np.testing.assert_array_equal(union,[1,1])

    def test_commit_before_reveal_and_probe_before_update(self):
        events = []
        class Stub:
            def predict(self,x,command):
                events.append('predict')
                return x,SimpleNamespace(options=x[:,None])
            def observe(self,pending,seen):
                events.append('write')
                return dict(choice=0,created=False,updated=False,error=0)
        def reveal(frame,*args):
            events.append('reveal')
            return frame
        with patch.object(r,'_reference',side_effect=reveal):
            r._experiment(211,1,4,{'bank':Stub()})
        self.assertEqual(events,['predict','reveal','predict','write']*35+
                         ['predict','reveal','write'])

    def test_verify_rebuilds_scores_and_detects_edits(self):
        ex = lag_core.Experiment('cpu')
        with patch.dict(r.SIZES,smoke=(4,2,4)):
            q = r.run('smoke',377,ex)
            def check():
                r.verify('smoke',377,q,ex.records,ex.selections)
            check()
            self.assertIsNone(q['decision'])
            self.assertEqual(q['summary']['strict']['transitions'],4)
            self.assertEqual(q['summary']['strict_lateral']['transitions'],2)
            self.assertEqual(q['memory']['bank']['predictions'],71)
            self.assertEqual(q['remembered']['familiar']['pristine_returns'],0)
            gates = r._stats(q,True)['decision']
            self.assertEqual(gates['passed'],all(v for k,v in gates.items() if k!='passed'))
            q['summary']['strict']['motion']['bank'] += .1
            with self.assertRaisesRegex(ValueError,'statistic'):
                check()
            q['forecast_sha256'] = 'a'*64
            with self.assertRaisesRegex(ValueError,'evidence'):
                check()
