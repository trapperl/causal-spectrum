"""081. Matched worlds, retained state, locked choices and saved-count checks."""
from unittest.mock import patch
import unittest

import numpy as np

import next_hidden as h


class Hidden(unittest.TestCase):
    def test_material_directions(self):
        frame = np.zeros((2, 8, 8), np.uint8)
        frame[:, 2, 4] = 1
        frame[:, 3, 4] = 2
        frame[:, 4, 2] = 1
        cmd = np.array([0, 1], np.uint8)
        before = frame.copy()
        left, right = h._step(frame, cmd, 0)
        self.assertEqual(left[3, 3], 1)
        self.assertEqual(right[3, 5], 1)
        np.testing.assert_array_equal(h._step(frame, cmd, 1), [right, left])
        vertical = h._step(frame, cmd, 2)
        np.testing.assert_array_equal(vertical[0], vertical[1])
        self.assertTrue((vertical[:, 2, 4]==1).all() and (vertical[:, 5, 2]==1).all())
        np.testing.assert_array_equal(frame, before)

    def test_selected_offsets_equal_full_window(self):
        frame = h.sand.scenes(141, 1, 2, h.SIDE)
        cmd = np.array([1, 0], np.uint8)
        offsets = (255,0,128,256,2,3,4,64,192,150)
        rows = h._inputs(frame, cmd, 2, offsets)
        self.assertTrue((rows[:, 3]==2).all())
        np.testing.assert_array_equal(np.delete(rows, 3, axis=1),
                                      h.world.candidates(frame, cmd)[:, offsets])

    def test_inference_uses_observation_not_condition_order(self):
        hyp = np.repeat(np.arange(3, dtype=np.uint8)[None, :, None, None], 2, axis=0)
        memory, errors = h.infer(hyp[:, [2, 0, 1]], hyp)
        np.testing.assert_array_equal(memory, [[2,0,1]]*2)
        self.assertFalse(memory.flags.writeable)
        self.assertTrue((errors.sum(2)==2).all())
        identical = hyp*0
        self.assertFalse(h.infer(identical, identical)[0].any())

    def test_swapped_and_blind_controls(self):
        counts = np.zeros((1,3,2,8),int)
        for law in range(3):
            counts[0,law,:,law] = law+1
        out = h.choose(counts, np.array([[2,0,1]]))
        self.assertEqual(out['memory'], [[[2,2],[0,0],[1,1]]])
        self.assertEqual(out['known'], [[[0,0],[1,1],[2,2]]])
        self.assertEqual(out['blind'], [[[2,2]]*3])
        self.assertEqual(out['swapped'], [[[1,1],[2,2],[0,0]]])
        self.assertEqual(h.choose(counts*0, np.array([[1,2,0]]))['memory'], [[[0,0]]*3])

    def test_decisions_and_pairing(self):
        actual = np.zeros((4,3,2,8),int)
        actual[:,0,:,0] = 10
        actual[:,1,:,1] = 10
        ids = np.tile([0,1,2], (4,1))
        errors = np.tile(1-np.eye(3,dtype=int), (4,1,1))
        terminal = dict(divergent=[10]*4, hits=dict(known=[[10]*3]*4, memory=[[10]*3]*4,
                         swapped=[[0]*3]*4, blind=[[5]*3]*4))
        stats = h._stats(errors, h.choose(actual, ids), actual, terminal, True)
        self.assertTrue(stats['decision']['passed'])
        self.assertEqual(stats['fraction_of_opportunity'], 1)
        self.assertEqual(stats['paired_grains']['blind']['se'], 0)
        stats = h._stats(errors*0, h.choose(actual*0, ids), actual*0, terminal, True)
        self.assertFalse(stats['decision']['identification'])
        self.assertFalse(stats['decision']['passed'])

    def test_lock_and_record_audit(self):
        events = []
        seed = 15180281
        offsets = list(h.world.hand(h.SIDE))

        class Spy:
            def select(self, x, y, count, selector_seed):
                return offsets

            def fit(self, name, x, y, groups, alphabet):
                return self

            def predict(self, x):
                events.append('predict')
                return x[:,0]

        choose, step = h.choose, h._step

        def traced(*args):
            events.append('step')
            return step(*args)

        def lock(scores, memory):
            events.append('locked')
            self.assertFalse(scores.flags.writeable or memory.flags.writeable)
            return choose(scores, memory)

        with patch.dict(h.SIZES, smoke=(2,2,1)), patch.object(h,'choose',lock), \
                patch.object(h,'_step',traced):
            r = h.run('smoke',seed,Spy())
            self.assertEqual(events, ['step']*3+['predict']*3+['step']*3+['predict']*9+
                             ['locked']+['step']*9)
            rows = r['test']+6*h.CELLS
            model = dict(conditional=dict(train=r['train'],score_rows=rows,vote_entries=3*rows,
                        input_width=11,target_bytes=[0,1,2],model=dict(tables=11)))
            log = [dict(seed=seed,rows=8192,candidates=257,selected=offsets)]
            h.verify('smoke',seed,r,model,log)
            self.assertIsNone(r['decision'])
            r['grains']['memory'] += 1
            with self.assertRaises(ValueError):
                h.verify('smoke',seed,r,model,log)
            r['grains']['memory'] -= 1
            r['memory'][0][0] = 1
            with self.assertRaises(ValueError):
                h.verify('smoke',seed,r,model,log)
