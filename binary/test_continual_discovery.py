"""091. Matched schedules, hidden outcomes, false alarms and transfer checks."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import continual_discovery as s
import lag_core


class Discovery(unittest.TestCase):
    def test_twins_and_schedule(self):
        for _,n,steps in s.SIZES.values():
            seed = 771
            start,rain,cmd = s._public(seed,91001,n,steps)
            np.testing.assert_array_equal(start[:n],start[n:])
            np.testing.assert_array_equal(rain[:,:n],rain[:,n:])
            np.testing.assert_array_equal(cmd[:,:n],cmd[:,n:])
            self.assertTrue((cmd[::2]!=cmd[1::2]).all())
            self.assertFalse(np.array_equal(start,s._public(seed,91002,n,s.HOLD)[0]))
            laws,ids,onset = s._laws(seed,n,steps)
            changed = laws[1:]!=laws[:-1]
            self.assertTrue((changed.sum(0)==3).all())
            self.assertTrue((changed[:,:n]==changed[:,n:]).all())
            self.assertTrue((steps-onset>=8).all())
            for i,t in enumerate(onset):
                other = (ids[i]+n)%(2*n)
                self.assertTrue((laws[:,other]<3).all())
                np.testing.assert_array_equal(laws[:t,ids[i]],laws[:t,other])
                self.assertTrue((laws[t:,ids[i]]==3).all())

    def test_reference_mask_only_after_change(self):
        x,_,cmd = s._public(47,91001,2,4)
        out,mask = s._reference(x,cmd[0],np.arange(4))
        self.assertFalse(mask[:3].any())
        truth,expected = s.novel._reference(x,cmd[0])
        self.assertTrue(expected[-1].any())
        np.testing.assert_array_equal(mask[-1],expected[-1])
        np.testing.assert_array_equal(out[-1],truth[-1])
        for k in range(3):
            np.testing.assert_array_equal(out[k],s.hidden._step(x,cmd[0],k)[k])

    def test_alarms_and_delay(self):
        laws,ids,onset = s._laws(71,4,20)
        control = (ids+4)%8
        log = np.zeros((20,8,4),int)
        log[onset[:3]+np.arange(3),ids[:3],1] = 1
        log[onset[1]+3,ids[1],1] = 1
        log[onset[0],control[0],1] = 1
        log[0,control[1],1] = 1
        d = s._detection(log,laws,ids,onset)
        self.assertEqual(d['lag'],[1,2,3,None])
        self.assertEqual(d['after_two'],.5)
        self.assertEqual(d['repeated'],.25)
        self.assertEqual(d['switch']['rate'],1/12)
        self.assertEqual(d['stable']['rate'],1/68)

    def test_reconstruct_slot_replacement(self):
        lo = 0
        hi = s.flow.INSIDE//10
        cmd = np.array([0,1,0,1,0,1])[:,None]
        event = np.array([[0,0,0,lo],[3,1,1,hi],[3,0,1,hi],
                          [4,1,1,hi],[0,0,0,lo],[3,1,1,hi]])[:,None]
        s.mem.replay(*event.transpose(2,0,1),cmd,2,False)
        for i,j,v in [(0,3,hi),(1,2,0),(2,1,1),(5,0,4)]:
            invalid = event.copy()
            invalid[i,0,j] = v
            with self.assertRaises(ValueError):
                s.mem.replay(*invalid.transpose(2,0,1),cmd,2,False)
        with self.assertRaises(ValueError):
            s.mem.replay(*event.transpose(2,0,1),cmd,2,True)
        with self.assertRaises(ValueError):
            s.mem.replay(*event.transpose(2,0,1),cmd,0,False)

    def test_no_feedback_before_lock_or_during_transfer(self):
        events = []
        def wrap(func,name):
            def call(*args):
                events.append(name)
                return func(*args)
            return call
        banks = []
        for capacity,masked in s.BANKS.values():
            lut = np.zeros(s.flow.KEYS,'u1')
            shifts = [x for x in s.flow._shifts(s.flow.FIT_ORDER) if x!='material']
            b = s.mem.Bank(['cpu'],lut,shifts,2,capacity=capacity,masked=masked)
            for method in ['predict','observe','freeze']:
                setattr(b,method,wrap(getattr(b,method),method))
            banks.append(b)
        with patch.object(s,'_reference',wrap(s._reference,'reveal')), \
                patch.object(s,'_public',wrap(s._public,'board')):
            s._experiment(47,1,14,banks)
        predict = ['predict']*3+['reveal']
        self.assertEqual(events,['board']+(predict+['observe']*3)*14+['freeze']*3+
                         ['board']+predict*s.HOLD+['freeze']*3)

    def test_review_checks_observations_and_scores(self):
        ex = lag_core.Experiment('cpu')
        seed = 187
        with patch.dict(s.SIZES,smoke=(4,2,14)):
            r = json.loads(s.shared_run.encode(s.run('smoke',seed,ex)))
            def check():
                s.verify('smoke',seed,r,ex.records,ex.selections)
            check()
            self.assertIsNone(r['decision'])
            decision = s._stats(r,True)['decision']
            self.assertEqual(decision['passed'],all(v for k,v in decision.items() if k!='passed'))
            r['transfer']['novel']['adaptive'] += .02
            with self.assertRaises(ValueError):
                check()
            r['transfer']['novel']['adaptive'] -= .02
            log = s._unpack(r['events'],(14,3,4,4))
            log[0,0,0,3] += 1
            r['events'] = s._pack(log)
            r['evidence_sha256'] = s._evidence(r)
            with self.assertRaisesRegex(ValueError,'twin history'):
                check()
