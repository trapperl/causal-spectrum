"""134. Check hidden-data isolation, replay and decision arithmetic on practice cases."""
from dataclasses import replace
from itertools import combinations
from unittest import TestCase

import numpy as np

import assess134 as a
import study134 as s


class Evaluation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = s.bridge131.load_table()

    def test_hidden_edits_cannot_change_placement(self):
        e, proxy, _ = s.inputs('pilot', 2, 4)
        k, x = s.study130.calibration(e)
        other = replace(e, labels=e.labels ^ ~k, commands=1-e.commands,
                        start=np.roll(e.start, 1, axis=2))
        q = s.choose(k, x, self.model, proxy)
        r = s.choose(*s.study130.calibration(other), self.model, proxy)
        for left, right in zip(q, r, strict=True):
            np.testing.assert_array_equal(left, right)

    def test_three_replays(self):
        for split in s.PILOT:
            args = (*s.inputs(split, 2, 8), self.model)
            row, ref = s.evaluate(*args), s.evaluate(*args, reference=True)
            self.assertEqual(a.summarize([row], 8), a.summarize([ref], 8))

    def test_single_exception_and_missed_exception(self):
        e, proxy, sites = s.inputs('spot', 0)
        k, x = s.study130.calibration(e)
        relation = (e.labels[..., 0] ^ e.labels[..., 1]).reshape(len(k), -1)
        minority = relation != (relation.sum(1)[:, None] > 288)
        np.testing.assert_array_equal(minority.sum(1), np.ones(len(k), int))
        np.testing.assert_array_equal(minority.argmax(1), sites)
        covered = (k.all(-1).reshape(len(k), -1) & minority).any(1)
        self.assertTrue(covered.any() and not covered.all())
        np.testing.assert_array_equal(s.adapt.gate(k, x), ~covered)
        with self.assertRaises(ValueError):
            s.evaluate(e, proxy, (sites+1) % 576, self.model)

    def test_conditional_discovery_probability(self):
        # Place one dissenting site at each address under identical public masks.
        k = s.study130.calibration(s.inputs('pilot', 0, 1)[0])[0]
        observed = np.repeat(k, 576, axis=0)
        x = np.zeros_like(observed)
        x[..., 1] = np.eye(576, dtype=bool).reshape(576, 24, 24) & observed[..., 1]
        self.assertEqual(int((~s.adapt.gate(observed, x)).sum()), int(k.all(-1).sum()))

    def test_matched_assignment_expectation(self):
        row = s.evaluate(*s.inputs('pilot', 1, 8), self.model)
        result = a.summarize([row], 8)
        k = result['uncertainty_choices']
        y = row[0]['errors']
        all_totals = []
        for subset in combinations(range(8), k):
            j = np.ones(8, int)
            j[list(subset)] = 0
            picked = y[np.arange(8), j]
            all_totals.append([picked.sum(), (picked == 0).sum()])
        expected = result['random_assignment']
        np.testing.assert_allclose(np.mean(all_totals, axis=0), [expected['errors'], expected['paths']])

    def test_reject_inconsistent_switch(self):
        row = s.evaluate(*s.inputs('stress', 1, 4), self.model)
        row[1]['use_u'][1] ^= True
        with self.assertRaises(ValueError):
            a.summarize([row], 4)

    def test_joint_decision(self):
        def mock(name):
            return dict(worlds=s.BATCH*s.BATCHES[name], comparisons={
                'adaptive_vs_uncertainty': dict(errors=dict(supported=True), paths=dict(total=0)),
                'adaptive_vs_combined': dict(errors=dict(total=0), paths=dict(supported=True))})
        record = {k: mock(k) for k in s.PILOT}
        record['spot']['comparisons'] = {}
        self.assertTrue(a.decision(record, True)['passed'])
        for stream, control, metric, field in [
                ('pilot', 'uncertainty', 'errors', 'supported'),
                ('stress', 'uncertainty', 'errors', 'supported'),
                ('pilot', 'combined', 'errors', 'total'),
                ('stress', 'combined', 'errors', 'total'),
                ('pilot', 'combined', 'paths', 'supported'),
                ('pilot', 'uncertainty', 'paths', 'total')]:
            record[stream]['comparisons']['adaptive_vs_'+control][metric][field] = (
                False if field == 'supported' else -1)
            self.assertFalse(a.decision(record, True)['passed'])
            record[stream] = mock(stream)
        with self.assertRaises(ValueError):
            a.decision(record, False)
        del record['spot']
        with self.assertRaises(ValueError):
            a.decision(record, True)
