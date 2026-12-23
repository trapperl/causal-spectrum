"""Causal access, intervention timing and adaptation controls, development seeds only."""
import unittest
from unittest.mock import patch

import numpy as np

import pend_adapt as lab
from batch_experiment import Ranker
from pend_experiment import SUITE


BASE = 6123456


class AdaptTests(unittest.TestCase):
    def test_split_and_exact_payload_marginal(self):
        for study in lab.STUDIES:
            pre, post, _, changed, push, event, impulse, _, _, _ = lab.scenario(study, BASE, 128)
            for a in (changed, ~changed):
                for b in (push, ~push):
                    mask = a & b
                    self.assertEqual(mask.sum(), 32)
                    np.testing.assert_array_equal(np.sort(pre[mask, 0]), np.sort(post[mask, 0]))
            np.testing.assert_array_equal(pre[:, 1:], post[:, 1:])
            np.testing.assert_array_equal(pre[~changed], post[~changed])
            self.assertTrue((event > 48).all())
            if study == '047':
                np.testing.assert_array_equal(event, impulse)
                np.testing.assert_allclose(pre[changed, 0]+post[changed, 0], .9)
            else:
                self.assertTrue((event < impulse).all())
                np.testing.assert_allclose(abs(pre[changed, 0]-post[changed, 0]), .4)

    def test_empirical_never_calls_physics(self):
        rng = lab.stream(BASE, 4)
        u = rng.normal(size=(16, 48))
        data = rng.normal(size=(16, 49, 4))*.01
        with patch.object(lab.pend, 'step', side_effect=AssertionError), \
             patch.object(lab.pend, 'fit', side_effect=AssertionError):
            ref = lab.signature(data, u)
            alarm = lab.empirical(ref, data[:, -25:], u[:, -24:])
            self.assertFalse(alarm.any())
            data[:, -25:, 2:] += ((-1.)**np.arange(25))[None, :, None]*.08
            self.assertTrue(lab.empirical(ref, data[:, -25:], u[:, -24:]).all())
            with self.assertRaises(ValueError):
                lab.signature(data[:, :-1], u)

    def test_future_labels_and_noise_cannot_change_prefix(self):
        prior = list(lab.scenario('046', BASE, 16))
        original = {}
        lab.run('046', BASE, 16, Ranker(), lambda: None, original)
        # Relabeling an identical motion must have no effect on any controller.
        prior[3] = ~prior[3]
        prior[4] = ~prior[4]
        relabeled = {}
        with patch.object(lab, 'scenario', return_value=prior):
            lab.run('046', BASE, 16, Ranker(), lambda: None, relabeled)
        self.assertEqual(original['actions'], relabeled['actions'])
        self.assertEqual(original['alarm'], relabeled['alarm'])
        # Perturb future observations, motion, impulse and event times.
        prior[1] = prior[0].copy()
        prior[5] = np.full(16, 70)
        prior[6] = np.full(16, 70)
        prior[7] = np.full((16, 2), -.55)
        prior[-1][:, 64:] *= -1
        changed = {}
        with patch.object(lab, 'scenario', return_value=prior):
            lab.run('046', BASE, 16, Ranker(), lambda: None, changed)
        for k in lab.ACTIVE:
            np.testing.assert_array_equal(np.array(original['actions'][k])[:, :64],
                                          np.array(changed['actions'][k])[:, :64])
        for k in ('adaptive', 'empirical'):
            for tr in (original, changed):
                stale, learned = (np.array(tr['actions'][m]) for m in ('stale', k))
                before = np.arange(lab.T) < np.asarray(tr['alarm'][k])[:, None]
                np.testing.assert_array_equal(learned[before], stale[before])

    def test_alarm_timing_and_control_tallies(self):
        for study in lab.STUDIES:
            trace = {}
            row = SUITE.block(study, BASE, 16, trace=trace)
            self.assertEqual(row['comparisons'], 16*SUITE.costs(study))
            cells = SUITE.decode(study, row['scores'], row['sizes'])
            changed = np.asarray(trace['changed'])
            when = np.asarray(trace['event'])
            for k in ('empirical', 'robust' if study == '045' else 'adaptive'):
                at = np.asarray(trace['alarm'][k])
                self.assertTrue(np.isin(at, [*lab.CHECKS, lab.T+1]).all())
                self.assertEqual(cells['detected'][k]['correct'],
                                 np.sum(changed & (at > when) & (at <= lab.T)))
                self.assertEqual(cells['false_alarm'][k]['correct'],
                                 np.sum((~changed) & (at <= lab.T)))
                self.assertEqual(cells['early'][k]['correct'], np.sum(changed & (at <= when)))
            if study == '045':
                self.assertEqual(cells['correct']['silent']['correct'], 8)
                self.assertEqual(cells['correct']['oracle']['correct'], 16)
                self.assertEqual(len(trace['paths']), 1)
                continue
            self.assertNotIn('always', cells['detected'])
            for name, path in trace['paths'].items():
                angle = abs(np.asarray(path)[..., :2].cumsum(-1))
                ok = (angle.max((1, 2)) <= .35) & (angle[:, -50:].max((1, 2)) <= .08)
                stale = np.asarray(trace['settled']['stale'])
                self.assertEqual(cells['settle'][name]['correct'], ok.sum())
                self.assertEqual(cells['rescue'][name]['correct'], np.sum(ok & ~stale))
                self.assertEqual(cells['harm'][name]['correct'], np.sum(stale & ~ok))
                self.assertEqual(cells['changed'][name]['correct'], ok[changed].sum())

    def test_rank_matches_bellman(self):
        params = lab.scenario('046', BASE, 16)[0]
        states = lab.stream(BASE, 5).uniform(-.02, .02, (16, 4))
        a, b, p = lab.pend.value(params)
        u = lab.pend.TORQUES[None, :, None]
        future = (a@states[..., None]).swapaxes(1, 2)+b.swapaxes(1, 2)*u
        cost = np.einsum('nki,nij,nkj->nk', future, p, future)+lab.pend.PRICE*u[..., 0]**2
        actual = lab.choose(lab.feedback(params), states, Ranker())
        np.testing.assert_array_equal(actual, lab.pend.TORQUES[cost.argmin(1)])


if __name__ == '__main__':
    unittest.main()
