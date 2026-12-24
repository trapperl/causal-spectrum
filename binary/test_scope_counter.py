"""119. Counterfactual interventions, source transfer and negative controls."""
from pathlib import Path
import json
from unittest import TestCase

import numpy as np

import scope_counter as study


class Counterfactuals(TestCase):
    def setUp(self):
        self.graph = study.design.frozen()

    def family(self, seed, group):
        original, law, target = study._setting(seed, group)
        c = study._calibrate(seed, group, self.graph, original, law, target)
        views, offsets, pins, _, source, _ = c
        f = study.alt.infer(self.graph, views, offsets, pins, source)
        return f, lambda b, x: study.world.step(x, target, law[b]), c

    def test_118_failure_was_informative(self):
        f, observe, c = self.family(21800100, 'double')
        record = Path(__file__).resolve().parents[1]/'results/118-pair/omission.json'
        previous = json.loads(record.read_bytes())
        self.assertEqual(len(f.options), 23)
        self.assertEqual(f.command, previous['command'])
        answer = f.ask(self.graph, 'safe', observe)
        self.assertEqual(len(answer['queries']), 1)
        self.assertEqual(answer['queries'][0]['sites'], [previous['site']])
        actual = study._setting(21800100, 'double')[1]
        self.assertEqual(set(f.options[answer['choice']]), set(actual[f.command]))
        self.assertEqual(c[3][f.command]['before'], 0)

    def test_every_counterfactual_response(self):
        f, _, _ = self.family(15400119, 'paired')
        # Make each surviving explanation the world in turn, without
        # changing any history or telling the learner which one it is.
        for i, option in enumerate(f.options):
            def observe(b, x):
                self.assertEqual(f.command, b)
                return study.world.step(x, f.labels, option)
            for policy in ('safe', 'target', 'pair'):
                arm = f.ask(self.graph, policy, observe)
                self.assertEqual(arm['survivors'], [i])
                first = arm['queries'][0]
                self.assertEqual(first['patterns'], 23 if policy == 'pair' else 12)
                self.assertEqual(first['worst'], 1 if policy == 'pair' else 12)
                self.assertLessEqual(sum(len(q['sites']) for q in arm['queries']), 2)

    def test_identical_histories_need_different_answers(self):
        seed = 15400120
        a, same, ca = self.family(seed, 'paired')
        b, changed, cb = self.family(seed, 'changed')
        m, merged, cm = self.family(seed, 'merged')
        self.assertEqual(ca[3], cb[3])
        self.assertEqual(ca[3], cm[3])
        self.assertEqual(a.options, b.options)
        self.assertEqual(a.options, m.options)
        stable = a.ask(self.graph, 'safe', same)
        shifted = b.ask(self.graph, 'safe', changed)
        repeated = m.ask(self.graph, 'safe', merged)
        self.assertEqual(len(stable['queries']), 1)
        self.assertEqual(shifted['queries'][0], repeated['queries'][0])
        self.assertEqual(len(shifted['queries']), 2)
        self.assertNotEqual(shifted['choice'], repeated['choice'])
        trusted = b.ask(self.graph, 'trust', changed)
        self.assertTrue(trusted['certified'])
        self.assertEqual(trusted['choice'], repeated['choice'])

    def test_no_witness_reduces_to_target_design(self):
        f, observe, _ = self.family(15400122, 'shuffled')
        f.witnesses.clear()
        self.assertEqual(f.ask(self.graph, 'safe', observe), f.ask(self.graph, 'target', observe))

    def test_no_special_query_after_complete_calibration(self):
        self.assertIsNone(self.family(15400124, 'ordinary')[0])

    def test_same_history_as_118_when_pairing_stable(self):
        seed = 15400119
        _, truth, target = study._setting(seed, 'paired')
        c = study._calibrate(seed, 'paired', self.graph, truth, truth, target)
        old = study.old.prior._calibrate(seed, 'double', self.graph, truth, target)
        self.assertEqual(old[1:4], c[1:4])
        for before, after in zip(old[-1], c[-1], strict=True):
            np.testing.assert_array_equal(before[0], after[0])

