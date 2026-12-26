"""Independent checks of matched schedules, budgets, score labels and replayed physics."""
from hashlib import sha256
import json
from unittest import TestCase

import numpy as np

import av_world
import gravity_check as reference
import identify_build as viewer
import identify_check as check
import pend_discover
from trio_arm import NOMINAL


class Protocol(TestCase):
    def test_blocked_comparison(self):
        # Three marginal wins within a single block are just one independent win.
        def compare(a, b):
            return viewer.compare(dict(selected=dict(clean=a), fixed=dict(clean=b)))
        self.assertEqual(compare([1, 0]*3, [0]*6), dict(wins=1, losses=0, ties=1, p=1.))
        self.assertEqual(compare([1]*9, [0]*9)['p'], .25)
        self.assertEqual(compare([1]*6, [1]*6)['ties'], 2)
        with self.assertRaises(ValueError):
            compare([1]*2, [1]*2)

    def test_matching(self):
        study = check.fresh()
        s = study.schedule
        for a in list(vars(s).values())+[study.disturbance, study.impulse]:
            x, y, z = np.split(a, 3)
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(y, z)
        self.assertTrue(np.all((s.change < study.disturbance)
                               & (study.disturbance < s.back) & (s.back < s.hit)))
        self.assertTrue(np.all(study.impulse*s.force < 0))

    def test_variable_mass_impulse_reduces_to_previous(self):
        rng = np.random.default_rng(12345)
        z = rng.normal(size=(64, 4))
        site = np.arange(64) % 2
        impulse = .09*rng.normal(size=64)
        np.testing.assert_allclose(check.strike(z, site, impulse, np.full(64, .45)),
                                   av_world.strike(z, site, impulse), atol=1.e-12)
        # An opposite impulse cancels even with unequal masses.
        mass = np.linspace(.13, 1.05, 64)
        moved = check.strike(z, site, impulse, mass)
        np.testing.assert_allclose(check.strike(moved, site, -impulse, mass), z, atol=1.e-12)

    def test_wrong_setting_then_recovery_and_stop(self):
        study = check.fresh(8, 98210)
        s = study.schedule
        n = len(s.hit)
        ticks = np.arange(check.END+1)[:, None]
        mid = (ticks >= s.change) & (ticks < s.back)
        log = np.zeros((check.END+1, n, 10))
        log[:, :, 6] = np.where(mid, study.truth, 0)
        log[:, :, 8] = np.where(study.value > .45, 1.5, .5)
        log[s.change[0], 0, 6] = 1
        log[s.hit[1]-1, 1, 6] = 2
        log[s.back[2]-11:s.back[2], 2, 6] = 0
        log[s.back[3]-10:s.back[3], 3, 6] = 0
        log[:, -1, 8] = .5
        last = np.full(n, check.END)
        reason = np.zeros(n, int)
        reason[4], last[4] = 2, s.change[4]+2
        m = check.measure(study, log, log[:, :, 6], last, reason)
        self.assertEqual(m['passed'][:5].tolist(), [1, 0, 0, 1, 0])
        self.assertEqual(m['clean'][:5].tolist(), [0, 0, 0, 1, 0])
        self.assertEqual(m['false_field'].sum(), 1)
        self.assertEqual(m['delay'][:5].tolist(), [6, 5, 5, 5, -1])
        self.assertFalse(m['passed'][-1])


class SavedResults(TestCase):
    @classmethod
    def setUpClass(cls):
        obj = json.loads((check.OUT/'scores.json').read_bytes())
        cls.studies = obj['studies']
        cls.digest = obj['sha256']
        cls.runs = json.loads((check.OUT/'replay.json').read_bytes())['runs']

    def test_manifest_and_old_controls(self):
        self.assertEqual(self.digest, sha256((check.OUT/'model.json').read_bytes()).hexdigest())
        self.assertEqual(set(self.studies), {'drag', 'motor', 'normal', 'reverse', 'fresh'})
        old = json.loads((reference.BASE/'gravity/scores.json').read_bytes())['rows']
        for case in ('drag', 'reverse'):
            row = self.studies[case]['rows']['previous']
            for k in ('fail', 'end', 'peak'):
                self.assertEqual(row[k], old[case][k])
        self.assertEqual(self.runs[0]['index'], old['drag']['fail'].index(2))
        for study in self.studies.values():
            for mode, row in study['rows'].items():
                for col in row.values():
                    self.assertEqual(len(col), len(study['truth']))
                ok = np.array(row['fail']) == 0
                np.testing.assert_array_equal(np.array(row['taps'])[ok], 0 if mode == 'none' else 101.25)
                expected = np.array(row['passed']) & ~np.array(row['early']) & ~np.array(row['wrong'])
                np.testing.assert_array_equal(row['clean'], expected)
                self.assertFalse((np.array(row['passed'], bool) & ~ok).any())

    def test_five_recorded_pairs(self):
        self.assertEqual(len(self.runs), 5)
        for run, case in zip(self.runs, ('drag', 'fresh', 'fresh', 'fresh', 'reverse'), strict=True):
            study = check.fresh() if case == 'fresh' else check.previous(case)
            s = study.schedule
            j = run['index']
            family, value = study.truth[j], study.value[j]
            self.assertEqual(run['truth'], family)
            for key, arm in [('adaptive', 'selected'), ('previous', 'previous')]:
                row = self.studies[case]['rows'][arm]
                data = np.array(run[key])
                self.assertEqual(len(data), row['end'][j]+1)
                t = np.arange(1, len(data))
                mid = (t >= s.change[j]) & (t < s.back[j])
                setting = np.where(mid, value, 1.)
                params = np.tile(NOMINAL, (len(t), 1))
                if family == 4:
                    params[mid, 0] = value
                if family == 3:
                    params[mid, 1:] *= value
                u = data[1:, 7]*(setting if family == 2 else 1.)
                g = 9.81*(setting if family == 1 else 1.)
                before = data[:-1, :4].copy()
                for tick, force in ((s.hit[j], s.force[j]), (study.disturbance[j], study.impulse[j])):
                    if 1 <= tick < len(data):
                        i = tick-1
                        before[i] = check.strike(before[i:i+1], s.site[j:j+1],
                                                 np.array([force]), params[i:i+1, 0])[0]
                expected = pend_discover.step(params, pend_discover.LENGTHS, before, u, g)
                np.testing.assert_allclose(expected, data[1:, :4], atol=3.e-6)
                self.assertAlmostEqual((data[:, 9]**2).sum(), row['taps'][j])
                self.assertAlmostEqual((data[161:, 7]**2).sum(), row['effort'][j])
                start, back = s.change[j], s.back[j]
                middle = data[start:back]
                applies = middle[:, 6] == family
                if family == 4:
                    applies &= (middle[:, 8] > 1.) == (value > .45)
                if family == 1:
                    applies &= middle[:, 8] < 0
                delay = next((i for i in range(5, len(applies)+1) if applies[i-5:i].all()), -1)
                self.assertEqual(delay, row['delay'][j])
                self.assertEqual(int(((middle[:, 6] != 0) & ~applies).any()), row['wrong'][j])
