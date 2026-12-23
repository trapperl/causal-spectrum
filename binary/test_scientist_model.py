"""024. Development examples for source discovery, transfer and scoring."""
import json
import unittest
from unittest.mock import patch
import numpy as np

import scientist_model as sm
import scientist_scene as scene
import scientist_plan as plan
import scientist_experiment as ex


class Tests(unittest.TestCase):
    def test_actuator_and_camera_across_seam(self):
        w = scene.worlds(2580400, 8)
        a = np.tile(plan.ACTIONS, (8, 1, 1))
        truth = scene.motion(w, a)
        table = ex._truth(w)
        np.testing.assert_allclose(np.einsum('atd,nd->nat', sm.DESIGN, table),
                                   truth, atol=1e-12)
        self.assertLess(abs(truth).max(), 16.)
        blank = scene.shutter(w, 2580400, 4100)
        frames = scene.record(w, a[:, 0], 2580400, 4110)
        self.assertLess(abs(sm.observe(blank, frames)-truth[:, 0]).max(), .15)

    def test_blind_hypothesis_and_rejection(self):
        q = sm.GRID
        learned = 4*q*(1-q)
        with patch.object(scene, 'response', side_effect=AssertionError):
            robot = sm.Scientist(2, [learned])
            for t in ex.FIXED:
                x = sm.DESIGN[t] @ np.stack([q, q+.35*learned]).T
                robot.update(np.array([t, t]), x.T)
        self.assertEqual([robot.names[j] for j in robot.winner], ['Linear', 'G1'])
        self.assertGreater(robot.prob[1, robot.winner[1]], .9)
        self.assertLess(abs(robot.curve[1]-q-.35*learned).max(), .01)
        with self.assertRaises(ValueError):
            robot.update(np.array([-1, 0]), np.ones((2, 4)))

    def test_compression_does_not_consult_hidden_functions(self):
        z = sm.GRID
        g = 4*z*(1-z*z)/(1+4*z*z)
        with patch.object(scene, 'response', side_effect=AssertionError):
            op = sm.compress(g)
            y = sm.evaluate(json.loads(json.dumps(op)))
        self.assertLess(abs(y-g).max(), 1e-6)
        self.assertLess(len(op['coef']), 6)
        for bad in [dict(coef=[np.nan], denom=0.), dict(coef=[2.], denom=-1.)]:
            with self.assertRaises(ValueError):
                sm.evaluate(bad)

    def test_independent_audit_can_veto_an_operator(self):
        z = sm.GRID
        d = 3*z*(1-z*z)/(1+2*z*z)
        curves = np.array([z+d, z+d*.8, z+d*.6])
        trials = np.tile(ex.FIXED, (3, 1))
        obs = (sm.DESIGN[trials] @ curves[:, None, :, None])[..., 0]
        ids = np.array([99, 99, 99])
        measured = (sm.DESIGN[ids] @ curves[..., None])[..., 0]
        yes, _ = sm.invent(curves, trials, (ids, measured), obs)
        no, _ = sm.invent(curves, trials, (ids, sm.DESIGN[ids] @ z), obs)
        self.assertEqual(len(yes), 1)
        self.assertFalse(no)

    def test_unseen_sequences_are_paired_and_disjoint(self):
        histories = [[np.array([i+k, 10*i+k]) for i in range(4)] for k in range(6)]
        panel = ex._heldout(histories, 2, 2580500, 4300, ex.TEST)
        for j in range(2):
            seen = np.vstack(histories)[:, j]
            self.assertFalse(np.isin(panel[j], np.r_[seen, 624-seen]).any())
            self.assertEqual(len(set(panel[j])), ex.TEST)

    def test_block_camera_only_and_trace(self):
        trace = {}
        record, times = ex.block('024', 2580600, 8, trace=trace)
        self.assertEqual(set(times), {'fit', 'planning', 'other'})
        self.assertEqual(record['comparisons'], 355000)
        dump = json.dumps(record['model'], allow_nan=False)
        self.assertNotIn('truth', dump)
        self.assertNotIn('kind', dump)
        self.assertEqual(len(trace['worlds']), 8)
        totals = record['totals']
        self.assertEqual(totals['early_precise']['active'], totals['same_data']['active'])
        self.assertEqual(totals['mix2']['active']['n'], 2*64)
        for j in range(4):
            self.assertEqual(sum(w['probes'][j]['hits'] for w in trace['worlds']),
                             totals[f'after{j+1}']['active']['correct'])
        # Changing only the evaluator's scoring function cannot influence
        # the library or frozen foreground model.
        with patch.object(ex, '_truth', side_effect=lambda w: np.tile(sm.GRID**2, (8, 1))):
            again, _ = ex.block('024', 2580600, 8)
        self.assertEqual(record['model'], again['model'])

    def test_fixture_and_vocabulary_consistency(self):
        self.assertEqual(len(set(ex.COLUMNS)), len(ex.COLUMNS))
        self.assertTrue(all(f'{g}/{a}' in ex.COLUMNS for g, pairs in ex.CONTRASTS.items()
                            for pair in pairs for a in pair))
        self.assertEqual(sum(map(len, ex.CONTRASTS.values())), 101)


if __name__ == '__main__':
    unittest.main()
