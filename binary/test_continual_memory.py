"""091–092. Independent streams, bounded writes, replay and exact device parity."""
import unittest

import numpy as np

import continual_memory as mem
import expand_switch
from frontier_flow import SIDE,INSIDE,FIT_ORDER,_shifts

SHIFTS = [x for x in _shifts(FIT_ORDER) if x!='material']


def blank(capacity=4,masked=False,devices=('cpu',)):
    return mem.Bank(devices,np.zeros(3*mem.K,'u1'),SHIFTS,2,capacity,masked)


def frame():
    return np.zeros((2,SIDE,SIDE),'u1')


def step(bank,seen,bit=0):
    pred,p = bank.predict(frame(),np.full(2,bit,'u1'))
    return pred, bank.observe(p,seen)


class Memory(unittest.TestCase):
    def test_evidence_thresholds_and_independence(self):
        b = blank()
        x = frame()
        x[0,2:10,1:101] = 1
        x[1,2:9,1:101] = 1
        pred,r = step(b,x)
        self.assertFalse(pred.flags.writeable)
        self.assertFalse(pred.any())
        self.assertEqual(r['created'].tolist(),[True,False])
        self.assertEqual(b.counts.sum(),INSIDE)
        self.assertFalse(b.coverage[1].any())
        self.assertEqual(b.active.tolist(),[3,0])

    def test_refine_existing_table_without_fragmentation(self):
        b = blank()
        step(b,frame()+1)
        y = frame()+1
        y[0,2:5,1:101] = 2
        pred,r = step(b,y)
        self.assertEqual(pred[0,3,5],1)
        self.assertEqual(r['error'].tolist(),[300,0])
        self.assertEqual(r['updated'].tolist(),[True,False])
        self.assertFalse(r['created'].any())
        self.assertEqual(b.counts.sum(),3*INSIDE)
        self.assertEqual(b.active.tolist(),[3,3])

    def test_new_command_and_overwrite(self):
        b = blank(1)
        step(b,frame()+1)
        _,info = step(b,frame()+2,1)
        self.assertFalse(info['created'].any())
        self.assertTrue(info['updated'].all())
        self.assertEqual(b.coverage.tolist(),[[3],[3]])
        _,info = step(b,frame()+2,0)
        self.assertTrue(info['created'].all())
        self.assertEqual(b.coverage.tolist(),[[1],[1]])
        self.assertEqual(b.counts.sum(),2*INSIDE)
        self.assertEqual(b.record()['occupied'],2)

    def test_probe_readonly_stale_and_foreign_feedback(self):
        b = blank()
        _,p = b.predict(frame(),np.zeros(2,'u1'))
        _,other = b.predict(frame(),np.ones(2,'u1'))
        with self.assertRaises(ValueError):
            blank().observe(p,frame())
        b.observe(p,frame()+1)
        with self.assertRaises(ValueError):
            b.observe(other,frame())
        h = b.freeze()
        _,last = b.predict(frame(),np.ones(2,'u1'))
        self.assertEqual(h,b.freeze())
        with self.assertRaises(ValueError):
            b.observe(last,frame())
        self.assertFalse(last.options.flags.writeable)
        mem.verify(b.record(),2,4,False,1,3,['cpu'])

    def test_familiar_predictions_and_mask(self):
        lut = np.random.default_rng(921).integers(3,size=mem.K*3,dtype='u1')
        x,rain,cmd = expand_switch._public(231,2,8)
        ref = expand_switch._cpu(lut,_shifts(FIT_ORDER),x,rain[:1],cmd[:1])[0]
        forced = mem.flow._force(x[:,None,None],rain[0])[:,0,0]
        for mask in (False,True):
            model = mem.Bank(['cpu'],lut,SHIFTS,2,4,mask)
            _,p = model.predict(forced,cmd[0])
            _,q = model.predict(forced,1-cmd[0])
            np.testing.assert_array_equal(p.options[:,:3],ref)
            self.assertTrue((p.options[:,3:]==255).all())
            self.assertEqual(np.array_equal(p.keys,q.keys),mask)

    def test_cuda_exact_lookup_and_updates(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        for capacity,masked in [(0,False),(1,False),(4,False),(4,True)]:
            b = blank(capacity,masked,('cpu','cuda'))
            for y,bit in [(1,0),(2,1),(1,0),(0,1)]:
                step(b,frame()+y,bit)
            b.freeze()
            b.predict(frame(),np.ones(2,'u1'))
            mem.verify(b.record(),2,capacity,masked,4,5,['cpu','cuda'])
