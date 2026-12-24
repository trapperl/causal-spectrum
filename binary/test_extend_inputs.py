"""095. Inputs, independent probes, held-out forecast order and evidence checks."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

import extend_inputs as m
import lag_core


class InputDiscovery(unittest.TestCase):
    def test_window_torus_and_old_addresses(self):
        x = m._scenes(101,95001,2)
        cmd = np.array([0,1],'u1')
        w = m._window(x,cmd).reshape(2,m.SIDE,m.SIDE,-1)
        self.assertEqual(w.shape,(2,64,64,170))
        for k in range(m.CMD):
            dy,dx = divmod(k,m.WIDTH)
            np.testing.assert_array_equal(w[:,:,:,k],
                np.roll(x,(m.RADIUS-dy,m.RADIUS-dx),axis=(1,2)))
        self.assertTrue((w[:,:,:,-1]==cmd[:,None,None]).all())
        self.assertEqual(m._old(),[84,71,97,85,72,169,83,70,96,98])
        for i,v in enumerate(m.VECTORS):
            required = set(m._oracle(v))
            self.assertEqual(required & set(m._old()),{m.CMD,m.MIDDLE})
            rand = m._random(209,i)
            self.assertTrue(len(set(rand))==10 and rand[0]==84 and rand[5]==169)

    def test_jumps_conserve_and_follow_command(self):
        start = m._scenes(286,95001,8)
        cmd = np.arange(8,dtype='u1')%2
        for stride in m.VECTORS:
            after = m._reference(start,cmd,stride)
            np.testing.assert_array_equal(after==2,start==2)
            np.testing.assert_array_equal((after==1).sum((1,2)),(start==1).sum((1,2)))
            blank = np.zeros_like(start)
            blank[:,0,0] = 1
            moved = m._reference(blank,cmd,stride)
            for i,action in enumerate(cmd.tolist()):
                dy,dx = (2*(2*action-1)*v for v in stride)
                self.assertEqual(moved[i,dy,dx],1)
                self.assertEqual(moved[i,0,0],0)

    def test_matched_probes_identical_old_inputs_opposite_labels(self):
        boards = m._scenes(161,95002,3)
        for i,stride in enumerate(m.VECTORS):
            frames,cmd,sites = m._probes(boards,95,i,stride)
            q = m._window(frames,cmd,sites).reshape(3,4,2,16,m.CMD+1)
            change = q[:,:,0]!=q[:,:,1]
            self.assertTrue((change.sum(3)==1).all())
            self.assertFalse(change[:,:,:,m._old()].any())
            for j,k in enumerate(m._oracle(stride)[2:]):
                self.assertTrue(change[:,j,:,k].all())
            truth = m._reference(frames,cmd,stride)
            labels = truth[np.arange(len(cmd))[:,None],sites[:,:,0],sites[:,:,1]]
            labels = labels.reshape(3,4,2,16)
            self.assertTrue((labels[:,:,0]==0).all() and (labels[:,:,1]==1).all())

    def test_sample_pairing(self):
        n = 7
        selected = m._sample(133,0,n).reshape(-1,2)
        self.assertEqual(selected.shape,(4096,2))
        self.assertEqual(len(np.unique(selected)),8192)
        self.assertTrue(((selected[:,0]//4096)%2==0).all())
        self.assertTrue((selected[:,0]+4096==selected[:,1]).all())
        self.assertLess(selected.max(),2*n*4096)

    def test_lock_before_reveal_and_audit(self):
        ex = lag_core.Experiment('cpu')
        events = []
        scenes,score,lock = m._scenes,m._score,m._lock
        def draw(seed,stream,n):
            if stream==95002:
                self.assertEqual(len(ex.records),12)
                self.assertEqual(len(ex.selections),3)
                self.assertTrue(all(v['score_rows']==0 for v in ex.records.values()))
                events.append('test')
            return scenes(seed,stream,n)
        def forecast(*args):
            data = lock(*args)
            self.assertTrue(all(not p.flags.writeable for row in data.values() for p in row))
            events.append('lock')
            return data
        def reveal(*args):
            events.append('reveal')
            return score(*args)
        with patch.dict(m.SIZES,smoke=(2,3)):
            with patch.object(m,'_scenes',draw),patch.object(m,'_score',reveal), \
                    patch.object(m,'_lock',forecast):
                result = m.run('smoke',945,ex)
            self.assertEqual(events,['test']+['lock']*3+['reveal']*3)
            r = json.loads(m.shared_run.encode(result))
            def review(d):
                m.verify('smoke',945,d,ex.records,ex.selections)
            review(r)
            self.assertIsNone(r['decision'])
            decision = m._stats(r,True)['decision']
            self.assertEqual(decision['passed'],all(decision[k] for k in ('exposure',*m.METRICS)))
            self.assertEqual(decision['all_inputs_recovered'],all(u['recovered'] for u in r['per_law']))
            bad = deepcopy(r)
            bad['overall']['motion']['paired']['old']['gain'] += .01
            with self.assertRaisesRegex(ValueError,'comparison'):
                review(bad)
            bad = deepcopy(r)
            bad['laws'][1]['counts'][0][2+m.FIELDS+3] = 1
            bad['evidence_sha256'] = m._evidence(bad)
            with self.assertRaisesRegex(ValueError,'score bounds'):
                review(bad)
            bad = deepcopy(r)
            bad['laws'][0]['selected'][0] = 177
            bad['evidence_sha256'] = m._evidence(bad)
            with self.assertRaisesRegex(ValueError,'discovered addresses'):
                review(bad)

    def test_cuda_selected_and_oracle(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        ex = lag_core.Experiment('cuda')
        x,c = m._paired(m._scenes(673,95001,2))
        y = m._reference(x,c,m.VECTORS[1]).ravel()
        w = m._window(x,c)
        _,models = m._fit(ex,673,1,w,y,2)
        models['oracle'] = ex.fit('hop1_oracle',w,y,m.lag_sand._groups(m._oracle(m.VECTORS[1])),3)
        test = m._scenes(673,95002,2)
        locked = m._lock(models,m._window(*m._paired(test)),m._probes(test,673,1,m.VECTORS[1]))
        self.assertEqual(set(locked),set(m.METHODS))
        for r in ex.records.values():
            self.assertEqual(r['vote_entries'],3*2*(2*64**2+128))
            self.assertGreater(r['predict_ns']['cuda'],0)
