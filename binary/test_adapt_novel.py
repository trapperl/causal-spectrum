"""089. Causal updates, independent memories, unseen dynamics and frozen transfer."""
import unittest
from unittest.mock import patch

import numpy as np

import adapt_law as law
import adapt_novel as s
import expand_switch
import lag_core
import shared_tables


SHIFTS = [lag for lag in s.flow._shifts(s.flow.FIT_ORDER) if lag!='material']


def mock_lut():
    return np.random.default_rng(12).integers(3,size=s.flow.KEYS,dtype=np.uint8)


class Novel(unittest.TestCase):
    def test_unfamiliar_and_conservative(self):
        x = np.zeros((2,9,9),np.uint8)
        x[:,[0,-1],:] = 2
        x[:,:,[0,-1]] = 2
        x[:,3,3] = 1
        x[:,6,3] = 1
        x[:,6,[2,4]] = 2
        y,v = s._reference(x,np.array([0,1],np.uint8))
        self.assertEqual((y[0,4,2],y[1,4,4]),(1,1))
        self.assertTrue((y[:,6,3]==1).all())
        self.assertTrue(v[0,4,2] and v[1,4,4] and v[:,4,3].all() and v[:,6,3].all())
        start,_,cmd = s._public(204,89001,4,2)
        new,_ = s._reference(start,cmd[0])
        np.testing.assert_array_equal((start==1).sum((1,2)),(new==1).sum((1,2)))
        np.testing.assert_array_equal(start==2,new==2)

    def test_cumulative_votes_match_original_voter(self):
        rng = np.random.default_rng(934)
        x = rng.integers(3,size=(2,700,10),dtype='u1')
        keys = (x @ (3**np.arange(9,-1,-1))).astype(np.int32)
        y = rng.integers(3,size=(2,700),dtype='u1')
        counts = np.zeros((2,law.KEYS,3),np.int64)
        counts,_ = law._cpu_update(counts,keys[:,:233],y[:,:233])
        counts,votes = law._cpu_update(counts,keys[:,233:],y[:,233:])
        self.assertEqual(counts.sum(),1400)
        query = rng.integers(3,size=(500,10),dtype='u1')
        for i in range(2):
            baseline = shared_tables.fit(x[i],y[i],s.hidden.world._groups(tuple(range(10))),3,3)
            rows = np.concatenate((x[i],query))
            np.testing.assert_array_equal(votes[i,rows @ (3**np.arange(9,-1,-1))],
                                          baseline.scores(rows))

    def test_frozen_lookup_and_command_mask(self):
        lut = mock_lut()
        x,r,c = s._public(221,89002,4,2)
        forced = s.flow._force(x[:,None,None],r[0])[:,0,0]
        inputs = np.stack([forced]*3)
        model = law.Learner(['cpu'],lut,SHIFTS,4)
        _,(keys,opts) = model.predict(inputs,c[0])
        _,(other,_) = model.predict(inputs,1-c[0])
        self.assertTrue((keys[0]!=other[0]).all())
        np.testing.assert_array_equal(keys[1],other[1])
        ref = expand_switch._cpu(lut,s.flow._shifts(s.flow.FIT_ORDER),x,r[:1],c[:1])[0]
        np.testing.assert_array_equal(opts,ref.transpose(1,0,2,3))

    def test_memories_separate_and_transfer_immutable(self):
        model = law.Learner(['cpu'],mock_lut(),SHIFTS,2)
        x = np.zeros((3,2,8,8),np.uint8)
        pred,pending = model.predict(x,np.zeros(2,np.uint8))
        snapshot = pred.copy()
        self.assertFalse(pred.flags.writeable)
        seen = np.zeros_like(x[0])
        seen[1] = 1
        model.observe(pending,seen)
        np.testing.assert_array_equal(model.counts[:,0],[[64,0,0],[0,64,0]]*2)
        np.testing.assert_array_equal(pred,snapshot)
        model.freeze()
        with self.assertRaises(ValueError):
            model.observe(pending,seen)
        with self.assertRaises(ValueError):
            model.table[0,0] = 2

    def test_no_peeking(self):
        events = []
        model = law.Learner(['cpu'],mock_lut(),SHIFTS,1)
        def watch(func,label):
            def wrapped(*args):
                events.append(label)
                return func(*args)
            return wrapped
        with patch.object(s,'_reference',watch(s._reference,'reveal')), \
                patch.object(model,'predict',watch(model.predict,'lock')), \
                patch.object(model,'observe',watch(model.observe,'update')), \
                patch.object(model,'freeze',watch(model.freeze,'freeze')):
            s._experiment(971,1,2,model)
        self.assertEqual(events,['lock','reveal','update']*2 + ['freeze'] +
                         ['lock']*8 + ['lock','reveal']*8 + ['freeze'])

    def test_review_counts_and_tampering(self):
        ex = lag_core.Experiment('cpu')
        with patch.dict(s.SIZES,smoke=(4,2,2)):
            r = s.run('smoke',271,ex)
            def verify():
                s.verify('smoke',271,r,ex.records,ex.selections)
            verify()
            self.assertIsNone(r['decision'])
            d = s._stats(r,True)['decision']
            self.assertEqual(d['passed'],all(d[k] for k in ('learning','transfer','motion','exposure')))
            self.assertIs(type(d['passed']),bool)
            self.assertEqual(r['update_votes'],2*2*2*law.KEYS*3)
            self.assertEqual(len(r['curve']),2)
            r['held']['novel']['adaptive'] += .01
            with self.assertRaises(ValueError):
                verify()
            r['held']['novel']['adaptive'] -= .01
            r['open_eight'][0][1] += 1
            r['evidence_sha256'] = s._evidence(r)
            with self.assertRaises(ValueError):
                verify()

    def test_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        model = law.Learner(['cpu','cuda'],mock_lut(),SHIFTS,2)
        s._experiment(352,2,2,model)
        for t in model.times.values():
            self.assertTrue(t['cuda']>0)
