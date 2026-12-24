"""094. Conservation, cross-region effects, hidden calibration and transfer locks."""
import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

import extend_mixed as m
import lag_core


class Mixed(unittest.TestCase):
    def test_hidden_bands_and_physics(self):
        laws = m._laws(922,12)
        for v in laws[:,1:-1]:
            starts = np.r_[0,1+np.flatnonzero(v[1:]!=v[:-1])]
            self.assertEqual(np.bincount(v[starts]).tolist(),[4]*3)
            self.assertGreaterEqual(np.diff(np.r_[starts,len(v)]).min(),6)
        source,_,cmd = m._public(921,94001,12,8)
        truth,_ = m._reference(source,cmd[0],laws)
        np.testing.assert_array_equal((source==1).sum((1,2)),(truth==1).sum((1,2)))
        np.testing.assert_array_equal(truth==2,source==2)
        # Independent oracle using only homogeneous simulators and the known map.
        options = np.stack([m.hidden._step(source,cmd[0],k) for k in range(3)],axis=1)
        codes = np.take_along_axis(m._known(laws),source[:,None],axis=3)
        np.testing.assert_array_equal(np.take_along_axis(options,codes,axis=1)[:,0],truth)

    def test_neighbor_blocks_and_arrival_adopts_new_rule(self):
        x = np.zeros((1,10,10),'u1')
        x[:,[0,-1]] = x[:,:,[0,-1]] = 2
        x[0,3,4] = x[0,4,4] = 1
        x[0,5,5] = 2
        labels = np.zeros((1,10),'u1')
        labels[:,4:] = 1
        cmd = np.ones(1,'u1')
        y,sides = m._reference(x,cmd,labels)
        self.assertTrue(sides[1][0,3,4])
        self.assertEqual(y[0,4,5],1)
        z,_ = m._reference(y,1-cmd,labels)
        self.assertEqual(z[0,5,6],1)  # Reversed drift after crossing the boundary.
        x[0,4,4] = 0
        other,_ = m._reference(x,cmd,labels)
        self.assertEqual(other[0,4,5],0)
        self.assertEqual(other[0,4,4],1)

    def test_crossing_requires_both_endpoints(self):
        x = np.zeros((1,10,10),'u1')
        x[0,3,4] = 1
        x[0,4,4] = 2
        labels = np.zeros((1,10),'u1')
        labels[:,4:] = 2
        y,sides = m._reference(x,np.ones(1,'u1'),labels)
        before = np.repeat(x[:,None],5,axis=1)
        after = np.repeat(y[:,None],5,axis=1)
        before[0,1,3,4] = 0
        before[0,2,4,5] = 1
        after[0,3,3,4] = 1
        after[0,4,4,5] = 0
        row = m._counts(x,y,before,after,labels,y!=x,sides)[0]
        self.assertEqual(row[:5].tolist(),[2,2,1,1,1])
        self.assertEqual(row[9::5].tolist(),[1,0,0,0,0])

    def test_readout_uses_observable_row_and_symbol(self):
        x = np.zeros((1,m.SIDE,m.SIDE),'u1')
        x[0,9,1:11] = 1
        pred = np.zeros((1,3,m.SIDE,m.SIDE),'u1')
        pred[0,0,9,1:11] = 1
        pred[0,1,9,11:31] = 1
        pred[0,2,9] = 1
        pred[0,1,1] = 1  # edited row never contributes
        err = m._mismatches(x,pred,np.zeros_like(x))
        self.assertFalse(err[:,1].any())
        maps = m._maps(err)
        self.assertEqual(maps[0,0,9].tolist(),[0,1,0])
        self.assertEqual(maps[0,2,9].tolist(),[0,0,0])
        self.assertEqual(maps[0,3,72].tolist(),[0,1,0])

    def test_transfer_is_locked_and_map_is_frozen(self):
        events,observed = [],[]
        def forecast(x,rain,cmd,maps):
            if maps is None:
                events.append('calibrate')
                return np.repeat(x[:,None],3,axis=1)
            self.assertFalse(maps.flags.writeable)
            diagnostic = maps.shape[1]==1
            events.append('oracle' if diagnostic else 'forecast')
            if not diagnostic:
                observed.append(maps.copy())
            return x.copy()
        original = m._reference
        def reveal(*args):
            events.append('reveal')
            return original(*args)
        with patch.object(m,'_reference',side_effect=reveal):
            m._experiment(976,2,4,forecast)
        self.assertEqual(events,['calibrate','reveal']*4+['forecast','oracle']*8+
                         ['forecast','oracle','reveal']*8)
        self.assertTrue(all(np.array_equal(v,observed[0]) for v in observed))
        self.assertFalse(observed[0].any())

    def test_cpu_lookup_and_control(self):
        x,rain,cmd = m._public(913,94002,3,8)
        table = np.random.default_rng(21).integers(3,size=m.flow.KEYS,dtype='u1')
        shifts = m.flow._shifts(m.flow.FIT_ORDER)
        expected = m.switch._cpu(table,shifts,x,rain[:1],cmd[:1])[0]
        frames = np.repeat(x[:,None],3,axis=1)
        maps = np.broadcast_to(np.arange(3,dtype='u1')[None,:,None,None],(3,3,m.SIDE,3))
        actual = m._predict(table,shifts,frames,rain[0],cmd[0],maps,False)
        np.testing.assert_array_equal(actual,expected)

    def test_verify_checks_counts_and_methods(self):
        ex = lag_core.Experiment('cpu')
        with patch.dict(m.SIZES,smoke=(4,2,4)):
            r = m.run('smoke',945,ex)
            def verify(q):
                m.verify('smoke',945,q,ex.records,ex.selections)
            verify(json.loads(m.shared_run.encode(r)))
            self.assertIsNone(r['decision'])
            self.assertIn('passed',m._stats(r,True)['decision'])
            bad = copy.deepcopy(r)
            bad['transfer']['sensitive']['local'] += .01
            with self.assertRaisesRegex(ValueError,'statistic'):
                verify(bad)
            bad = copy.deepcopy(r)
            bad['online'][0][0][9] = bad['online'][0][0][4]+1
            bad['evidence_sha256'] = m._evidence(bad)
            with self.assertRaisesRegex(ValueError,'step counts'):
                verify(bad)

    def test_cuda_symbol_and_row_lookup(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        rng = np.random.default_rng(39)
        x,rain,cmd = m._public(398,94001,3,8)
        maps = rng.integers(3,size=(3,4,m.SIDE,3),dtype='u1')
        lut = rng.integers(3,size=m.flow.KEYS,dtype='u1')
        args = lut,m.flow._shifts(m.flow.FIT_ORDER),np.repeat(x[:,None],4,axis=1),rain[0],cmd[0],maps
        np.testing.assert_array_equal(m._predict(*args,False),m._predict(*args,True))
