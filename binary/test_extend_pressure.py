"""093. Verify bounded storage, circular replacement and pre-write recall."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import extend_pressure as p
import extend_slots as s
import lag_core


def _bank(capacity=3,compact=True,devices=('cpu',)):
    shifts = [x for x in p.flow._shifts(p.flow.FIT_ORDER) if x!='material']
    cls = s.Compact if compact else p.mem.Bank
    return cls(devices,np.zeros(3*p.mem.K,'u1'),shifts,1,capacity=capacity)


def _step(bank,seen,command=0):
    _,pending = bank.predict(np.zeros_like(seen),np.array([command],'u1'))
    return bank.observe(pending,seen)


class Pressure(unittest.TestCase):
    def test_streams_and_random_return_order(self):
        laws,seg = p._laws(77,24,5)
        self.assertEqual(laws.shape,(65,24))
        relative = set()
        for i in range(24):
            lengths = np.bincount(seg[:,i])
            self.assertEqual(sorted(lengths),[4]*4+[5]*5+[6]*4)
            codes = laws[np.r_[0,lengths.cumsum()[:-1]],i]
            self.assertEqual(set(codes[::2]),{0,1,2})
            intro,back = codes[1:6:2],codes[7::2]
            self.assertEqual(set(intro),{3,4,5})
            self.assertEqual(set(back),set(intro))
            relative.add(tuple(intro.tolist().index(x) for x in back))
        self.assertGreater(len(relative),3)
        x,rain,cmd = p._public(77,24,65)
        self.assertTrue((cmd[:-1:2]+cmd[1::2]==1).all())

    def test_rise_distinct_and_conservative(self):
        frame = np.zeros((1,9,9),'u1')
        frame[:,[0,-1]] = 2
        frame[:,:,[0,-1]] = 2
        frame[0,1,4] = 1
        frame[0,4,4] = 1
        for bit in (0,1):
            source = np.repeat(frame,6,axis=0)
            out = p._reference(source,np.full(6,bit,'u1'),np.arange(6))
            self.assertEqual(out[5,3,4],1)
            self.assertEqual(out[5,1,4],1)
            self.assertTrue(((out==1).sum((1,2))==2).all())
            np.testing.assert_array_equal(source==2,out==2)
            self.assertEqual(len({row.tobytes() for row in out[3:]}),3)
            self.assertFalse(any(np.array_equal(a,b) for a in out[:3] for b in out[3:]))

    def test_budget_and_archive_are_real(self):
        x = np.ones((1,128,128),'u1')
        for name,(capacity,compact) in s.METHODS.items():
            b = _bank(capacity,compact)
            self.assertEqual(b.counts.size,p.mem.K*3*(1 if compact else capacity))
            _step(b,x)
            first = b.table[0,0].copy()
            info = _step(b,x*2)
            self.assertTrue(info['created'][0])
            np.testing.assert_array_equal(first,b.table[0,0])
            self.assertEqual(b.counts[0,0,:,1].sum(),0 if compact else p.flow.INSIDE)
            r = s.record(b,compact)
            self.assertEqual(r['bytes_per_world']<=s.BUDGET,name!='dense3')
            self.assertEqual(r['bytes_per_world'],
                b.counts.nbytes+b.table.nbytes+b.base.nbytes+b.active.nbytes+
                b.coverage.nbytes+b.cursor.nbytes+10*4)

    def test_archived_winner_can_be_used_without_its_counts(self):
        x = np.ones((1,128,128),'u1')
        for compact in (True,False):
            b = _bank(compact=compact)
            _step(b,x)
            _step(b,x*2)
            observed = x.copy()
            observed[0,2:5,1:101] = 2
            info = _step(b,observed)
            self.assertEqual(info['choice'][0],3)
            self.assertEqual(info['error'][0],300)
            self.assertEqual(info['updated'][0],not compact)
            self.assertFalse(info['created'][0])
            # A new command can extend only a writable slot.
            fresh = _step(b,np.where(np.indices(x.shape)[2]%2,1,2).astype('u1'),1)
            self.assertEqual(fresh['created'][0],compact)
            self.assertEqual(fresh['choice'][0],5 if compact else 3)

    def test_replayed_eviction_disqualifies_return(self):
        # Slot 3 on return has the same number but different contents.
        log = np.array([[27,5000],[28,5000],[27,5000],[3,10]],dtype=np.uint16)[:,None]
        actions = np.zeros((4,1),'u1')
        self.assertEqual(s.replay(log,actions,2,True).tolist(),[3])
        with self.assertRaises(ValueError):
            s.replay(log,actions,3,True)
        laws = np.array([3,4,5,3,4,5])[:,None]
        first = np.ones_like(laws,bool)
        intro = np.arange(6)[:,None]<3
        tags = np.array([27,28,27,3,4,3])[:,None]
        evicted,retained = p._retention(tags,laws,intro,~intro,first,first)
        self.assertEqual(evicted[:,0].tolist(),[True,False,False])
        self.assertEqual(retained[:,0].tolist(),[False,True,True])

    def test_no_target_before_commit_after_probe(self):
        events = []
        class Stub:
            def predict(self,x,c):
                events.append('predict')
                return x,SimpleNamespace(options=x[:,None])
            def observe(self,pending,y):
                events.append('observe')
                return dict(choice=0,created=False,updated=False,error=0)
        def reveal(x,*_):
            events.append('reveal')
            return x
        with patch.object(p,'_reference',side_effect=reveal):
            p._experiment(292,1,3,{'bank':Stub()})
        self.assertEqual(events,['predict','reveal','predict','observe']*38+
                         ['predict','reveal','observe'])

    def test_saved_record_reconstructs_and_checks_budget(self):
        ex = lag_core.Experiment('cpu')
        with patch.dict(p.SIZES,smoke=(4,2,3)):
            r = p.run('smoke',189,ex)
            def check(value):
                p.verify('smoke',189,value,ex.records,ex.selections)
            check(r)
            self.assertEqual(r['summary']['strict']['transitions'],6)
            self.assertIsNone(r['decision'])
            decision = p._stats(r,True)['decision']
            self.assertEqual(decision['passed'],all(v for k,v in decision.items() if k!='passed'))
            bad = deepcopy(r)
            bad['memory']['compact3']['count_bytes'] *= 3
            bad['evidence_sha256'] = p._evidence(bad)
            with self.assertRaisesRegex(ValueError,'layout'):
                check(bad)
            r['remembered']['dense2']['replacements'] += 1
            with self.assertRaises(ValueError):
                check(r)

    def test_cuda_archive_extension_and_replacement(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        bank = _bank(2,True,('cpu','cuda'))
        x = np.ones((1,128,128),'u1')
        for y,command in [(x,0),(x*2,1),(x*2,0),(x,0)]:
            _step(bank,y,command)
        y = np.where(np.indices(x.shape)[2]%2,1,2).astype('u1')
        _step(bank,y)
        self.assertGreater(bank.creations,2)
        self.assertTrue(all(d['cuda']>0 for d in bank.times.values()))
