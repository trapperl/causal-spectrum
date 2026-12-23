"""Independent tests for mining, exact verification and active reset selection."""
from fractions import Fraction as F
from itertools import combinations
import json
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
import free_laws as law


BASE = 9013800


class LawDiscovery(unittest.TestCase):
    def test_all_pairs_against_independent_mechanics(self):
        params = law.pend.draw(BASE, 19)
        samples = law._matrix(law.pend.expected_law(params))
        # The separate rational implementation matches 051 well off its proof grid.
        exact = []
        for row in params:
            values, denominator = law.reference(*[F(float(t)).limit_denominator(10**7) for t in row])
            exact.append([float(x/denominator) for x in values])
        np.testing.assert_allclose(exact, samples, atol=1.e-9)
        verified = law.certified()
        found = set()
        active = np.nonzero((samples != 0.).all(0))[0]
        for i, j in combinations(active, 2):
            first = samples[0, i]/samples[0, j]
            frac = F(first).limit_denominator(4)
            if abs(frac.numerator) in range(1, 5) and np.allclose(
                    samples[:, i], float(frac)*samples[:, j], atol=1.e-10, rtol=1.e-10):
                found.add((i, j, frac.numerator, frac.denominator))
        self.assertEqual(verified, found)
        self.assertEqual(len(verified), 25)
        self.assertEqual(law._independent(verified), 13)
        self.assertEqual(len(law.PAIRS), 1953)
        self.assertEqual(len(law.LABELS), len(set(law.LABELS)))

    def test_blind_recovery_on_permuted_unrelated_terms(self):
        rng = law.stream(BASE, 10)
        obs = rng.normal(size=(64, len(law.LABELS)))
        i, j, k, l = sorted(rng.choice(obs.shape[1], 4, replace=False))
        obs[:, i] = -3*obs[:, j]/4
        obs[:, k] = 4*obs[:, l]
        with patch.object(law, 'certified', side_effect=AssertionError), \
             patch.object(law, 'reference', side_effect=AssertionError):
            spec = law.mine(obs)
        self.assertIn([i, j, -3, 4], spec['ids'][:spec['accepted']])
        self.assertIn([k, l, 4, 1], spec['ids'][:spec['accepted']])
        self.assertNotIn([i, j, 3, 4], spec['ids'])
        self.assertTrue(law.confirm(obs, [[i, j, -3, 4]]).all())
        self.assertFalse(law.confirm(obs, [[i, j, 3, 4]]).any())
        zeros = np.zeros_like(obs)
        self.assertEqual(law.mine(zeros)['accepted'], 0)
        self.assertFalse(law.confirm(zeros, spec['ids']).any())
        with self.assertRaises(ValueError):
            law.mine(obs[:, :-1])

    def test_scoring_does_not_refit_and_counts_fakes(self):
        valid = sorted(law.certified())
        wrong = [[i, j, -a, b] for i, j, a, b in valid]
        spec = dict(ids=wrong, accepted=len(wrong))
        body = law._matrix(law.pend.expected_law(law.pend.draw(BASE, 16)))
        with patch.object(law, 'mine', side_effect=AssertionError):
            rows = law._proportions(spec, body)
        for key in ('precision', 'replication', 'recall', 'nonunit', 'independent'):
            self.assertEqual(rows[key]['correct'], 0)
        self.assertEqual(rows['false']['correct'], len(valid))
        rows = law._proportions(dict(ids=valid, accepted=len(valid)), body)
        self.assertEqual(rows['false']['correct'], 0)
        for key in ('precision', 'replication', 'recall', 'nonunit', 'independent'):
            self.assertEqual(rows[key]['correct'], rows[key]['n'])

    def test_prior_observation_scored_outside_top_list(self):
        prior = (law.LABELS.index('shoulder / vw sin(r)'),
                 law.LABELS.index('shoulder / w² sin(r)'), 2, 1)
        valid = sorted(law.certified()-{prior})+[prior]
        fits = law._matrix(law.pend.expected_law(law.pend.draw(BASE, 16)))
        for count, expect in [(len(valid)-1, 0), (len(valid), 1)]:
            rows = law._proportions(dict(ids=valid, accepted=count), fits)
            self.assertEqual(rows['factor_two'], dict(correct=expect, n=1))

    def test_targeted_choice_matches_direct_covariance_recomputation(self):
        rng = law.stream(BASE, 11)
        z = rng.normal(size=(1, 40, 5))
        panel = rng.normal(size=(1, 10, 5))
        menu = rng.normal(size=(1, 4, 10, 5))
        fit = (rng.normal(size=(1, 30, 2)), np.array([[0., -.6, 0.]]))
        rank = Ranker()
        with patch.object(law.pend, 'acceleration', side_effect=AssertionError), \
             patch.object(law.pend, 'expected_law', side_effect=AssertionError):
            choices = law.select(z, fit, panel, menu, rank, lambda: None)
        self.assertEqual(rank.count, 2*4*10)
        self.assertEqual(set(choices), set(law.POLICIES[:-1]))
        np.testing.assert_array_equal(choices['uniform'], menu[:, :, 0])
        np.testing.assert_allclose(choices['passive'][..., 2:4], menu[:, :, 0, 2:4]*.15)
        x = law._features(z, fit[1])[0]
        interest = (law._features(panel, fit[1])-law._features(law._still(panel), fit[1]))[0]
        gram = x.T@x+.1*np.eye(30)
        for j in range(4):
            options = law._features(menu[:, j], fit[1])[0]
            def uncertainty(row):
                cov = np.linalg.inv(gram+np.outer(row, row))
                return np.trace(interest@cov@interest.T)
            best = np.argmin([uncertainty(row) for row in options])
            np.testing.assert_array_equal(choices['targeted'][0, j], menu[0, j, best])
            gram += np.outer(options[best], options[best])

    def test_zero_noise_and_velocity_controls(self):
        params = law.pend.draw(BASE, 16)
        z = law.pend._samples(params, law.stream(BASE, 9), 10, 'folded')
        z[..., -1] = 0.
        before = z.copy()
        obs, y = law._measure(params, z, np.zeros((2, 16, 10, 4)))
        np.testing.assert_array_equal(obs, z)
        np.testing.assert_array_equal(z, before)
        np.testing.assert_allclose(y, law.pend.acceleration(params, z))
        truth = law.pend.expected_law(params)
        for contrast in (False, True):
            err = law._velocity_score(params, z, dict(oracle=truth), contrast)
            self.assertLess(err['oracle'].max(), 1.e-10)

    def test_both_studies(self):
        for s in law.STUDIES:
            rank, trace = Ranker(), {}
            totals, model = law.run(s, BASE, 16, rank, lambda: None, trace=trace)
            self.assertEqual(rank.count, 16*law.comparisons(s))
            self.assertLess(len(json.dumps(model, allow_nan=False, indent=2)), 128*1024)
            self.assertEqual(totals.keys(), law.GROUPS[s].keys())
            for g, row in totals.items():
                self.assertEqual(tuple(row), law.GROUPS[s][g])
                n = dict(precision=16, replication=256, recall=25, nonunit=13,
                         independent=13, false=1953, factor_two=1, confirm=256).get(g, 16)
                self.assertEqual({v['n'] for v in row.values()}, {n})
                self.assertTrue(all(0 <= v['correct'] <= n for v in row.values()))
            if s == '054':
                self.assertEqual(model['proposals'], law.mine(np.array(trace['fits'])))
                self.assertEqual(model['proposals'], trace['proposals']['pooled'])
            else:
                self.assertEqual(model['ids'], trace['top'])
                for method, e in trace['velocity_error'].items():
                    self.assertEqual(totals['velocity'][method]['correct'], (np.array(e) <= .1).sum())
                self.assertEqual(set(trace['chosen']), set(law.POLICIES[:-1]))
                for choices in trace['chosen'].values():
                    self.assertEqual(np.shape(choices), (16, law.ROUNDS, 5))
                    np.testing.assert_array_equal(np.array(choices)[..., 4], 0.)


if __name__ == '__main__':
    unittest.main()
