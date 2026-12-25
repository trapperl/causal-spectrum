"""136. End-to-end checks on separate practice cohorts, without test or fit roots."""
from dataclasses import replace
from fractions import Fraction
import json
from unittest import TestCase

import numpy as np

import decide136 as d
import except135
import study136 as s
import train136


class Selector(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = train136.table()
        cls.row = s.evaluate(*s.world.inputs('practice', 0), cls.table)
        cls.model = json.loads(train136.encode(s.fit([cls.row])))
        cls.e, cls.p, cls.codes = s.world.inputs('practice', 1)
        cls.args = cls.e, cls.p, cls.codes, cls.table
        cls.out = s.evaluate(*cls.args, cls.model)
        cls.k0, cls.x0 = s.study130.calibration(cls.e)
        *_, cls.k, cls.x = s.question(cls.e, cls.p, cls.k0, cls.x0, cls.table, False)

    def test_fit_signs_and_schema(self):
        self.assertEqual(self.model['training']['worlds'], len(self.row['x']))
        self.assertEqual(train136.digest(self.model), train136.digest(s.fit([self.row])))
        y = self.row['errors']
        for name, mask, target in [
                ('selector', self.row['distinct'], y[:, 2]-y[:, 0]),
                ('basic', self.row['distinct'], y[:, 2]-y[:, 0]),
                ('free', self.row['unlocked'], y[:, 1]-y[:, 0]),
                ('ask', np.ones(len(y), bool), y[:, 3]-y[:, 2])]:
            expected = round(Fraction(int(target[mask].sum())*s.trees.SCALE, int(mask.sum())))
            self.assertEqual(self.model[name]['mean'], expected)
        with self.assertRaises(ValueError):
            s.fit([])
        with self.assertRaises(ValueError):
            s.fit([self.row, dict(self.row, names=([], []))])

    def test_reference_and_controls(self):
        ref = s.evaluate(*self.args, self.model, reference=True)
        self.assertEqual(self.out['digest'], ref['digest'])
        # Form the candidate maps using 135 directly, including the no-reply fallback.
        pre = except135.complete(self.k0, self.x0, self.table)[0]
        post = except135.complete(self.k, self.x, self.table)[0]
        controls = np.concatenate((post[:, [0, 1, 5]], pre[:, 5:6]), axis=1)
        scores = s.spread133.measure(self.e, controls)
        for key, field in [('errors', 'errors'), ('link_errors', 'links')]:
            np.testing.assert_array_equal(scores[key], self.out[field][:, :4])
            picked = np.where(self.out['ask'], scores[key][:, 2], scores[key][:, 3])
            np.testing.assert_array_equal(self.out[field][:, s.ARMS.index('budget')], picked)
        self.assertEqual(int(self.out['ask'].sum()), 24)

    def test_masked_truth_and_private_future_do_not_leak(self):
        changed = replace(self.e, labels=self.e.labels ^ ~self.k, commands=1-self.e.commands,
                          start=np.roll(self.e.start, 1, axis=1))
        # Only the evaluator can see the edited hidden directions, start and commands.
        a = s.evaluate(self.e, self.p, self.codes, self.table)
        b = s.evaluate(changed, self.p, self.codes, self.table)
        self.assertFalse(np.array_equal(a['errors'], b['errors']))
        for key in ('x', 'z', 'distinct', 'unlocked'):
            np.testing.assert_array_equal(a[key], b[key])
        other = s.evaluate(changed, self.p, self.codes, self.table, self.model)
        for key in ('ask', 'value', 'change', 'predictions'):
            np.testing.assert_array_equal(self.out[key], other[key])

    def test_family_codes_are_scorer_only(self):
        codes = (self.codes+1) % len(s.world.KINDS)
        wrong = s.evaluate(self.e, self.p, codes, self.table, self.model)
        self.assertFalse(np.array_equal(self.out['codes'], wrong['codes']))
        for key in self.out.keys()-{'codes', 'digest'}:
            np.testing.assert_array_equal(self.out[key], wrong[key])

    def test_four_board_decision_precedes_reply(self):
        before = d.public(self.k0, self.x0, d.candidates(self.k0, self.x0, self.table))
        use, values = s.ask(self.model, before)
        np.testing.assert_array_equal(self.out['ask'], use)
        np.testing.assert_array_equal(self.out['value'], values)
        # Changing every unobserved sign reverses all 144 fresh readings.
        other = replace(self.e, labels=self.e.labels ^ ~self.k0)
        row = s.evaluate(other, self.p, self.codes, self.table)
        np.testing.assert_array_equal(row['z'], d.matrix(before))
        *_, k, x = s.question(other, self.p, self.k0, self.x0, self.table, False)
        np.testing.assert_array_equal(k, self.k)
        np.testing.assert_array_equal(x ^ self.x, k & ~self.k0)
        maps = d.candidates(k, x, self.table)[0]
        np.testing.assert_array_equal(maps[:, 0] & k, x)

    def test_quota_and_stable_ties(self):
        # Eight high scores at the end, twenty-four tied low scores at the front.
        before = {'score': (np.arange(32) >= 24).astype(int)}
        tree = dict(mean=0, n_features=1, scale=s.trees.SCALE,
                    trees=[[0, 0, -2, 1]]+[0]*(s.trees.ROUNDS-1))
        model = dict(public=['score'], ask=tree)
        for reference in (False, True):
            use, values = s.ask(model, before, reference)
            np.testing.assert_array_equal(values, [-2]*24+[1]*8)
            np.testing.assert_array_equal(use, [True]*16+[False]*8+[True]*8)
        with self.assertRaises(ValueError):
            s.ask(model, {'score': np.arange(31)})
        with self.assertRaises(ValueError):
            s.ask(model, {'other': np.arange(32)})
