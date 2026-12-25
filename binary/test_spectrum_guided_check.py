"""Paired scoring, CPU fallback and work accounting on development cases only."""
from copy import deepcopy
from dataclasses import replace
import json
from unittest import TestCase
from unittest.mock import patch

import spectrum_guided_check as check


class Evaluation(TestCase):
    def test_paired_test(self):
        self.assertEqual(check._paired([True, False], [True, False])['p_two_sided'], 1)
        g = [False]*7 + [True, False]
        w = [True]*8 + [False]
        result = check._paired(g, w)
        self.assertEqual(result, dict(guided_only=0, wider_only=7, both=1, neither=1,
                                      p_two_sided=2/128))
        self.assertEqual(check._paired(w, g)['p_two_sided'], result['p_two_sided'])
        self.assertEqual(check._paired([True]*8+[False], [False]*8+[True])['p_two_sided'],
                         20/512)

    def test_deadline_fallback_and_charged_work(self):
        def row():
            plans = {name: dict(distance=10 if name == 'original' else 0,
                                wrong_forecast_cells=1 if name == 'original' else 0,
                                graph_steps=2, projected=3, packed=4, cuts=5, endings=6)
                     for name in check.ARMS}
            return dict(plans=plans)

        limit = check.LIMIT_NS
        times = [dict(original=10, wider=limit, guided=limit+1),
                 dict.fromkeys(check.ARMS, limit+1)]
        rows = [row(), row()]
        snapshot = deepcopy(rows)
        summary, paired = check.summarize(rows, times)
        self.assertEqual(snapshot, rows)
        self.assertEqual(paired['wider_only'], 1)
        self.assertEqual(paired['neither'], 1)
        self.assertEqual(summary['wider']['exact'], 1)
        self.assertEqual(summary['wider']['late'], 1)
        self.assertEqual(summary['wider']['missing'], 1)
        self.assertEqual(summary['guided']['exact'], 0)
        self.assertEqual(summary['guided']['late'], 2)
        self.assertEqual(summary['guided']['endpoint_errors'], 10)
        self.assertEqual(summary['guided']['wrong_forecast_cells'], 1)
        self.assertEqual(summary['guided']['projected'], 6)
        self.assertEqual(summary['guided']['packed'], 8)

    def test_work_limits(self):
        check._check_work(dict(graph=2622, projected=32800, packed=64))
        for graph, projected, packed in ((2623, 0, 0), (0, 32801, 64), (0, -1, 0)):
            with self.assertRaises(ValueError):
                check._check_work(dict(graph=graph, projected=projected, packed=packed))

    def test_exact_initial_skips_retries(self):
        empty, _ = check.demo._challenge(check.demo.SEED, 20)
        with patch.object(check.demo, '_challenge', return_value=(empty & False, (0,)*32)), \
                patch.object(check.spectrum_guided, 'retry', side_effect=AssertionError):
            row, times = check.trial(check.demo.SEED)
        self.assertEqual(len(set(times.values())), 1)
        for plan in row['plans'].values():
            self.assertEqual(plan, row['plans']['original'])
            self.assertEqual(plan['projected'], 0)
            self.assertEqual(plan['distance'], 0)

    def test_replay_saved_controls_with_retry(self):
        old = json.loads(check.SAVED.read_bytes())['rows'][0]
        before = check.spectrum_plan._Flow.project

        def retry(links, start, goal, first):
            stats = dict(graph=2, projected=4, packed=10, cuts=1, endings=3)
            return replace(first, expanded=first.expanded+2+64*10), stats

        with patch.object(check.spectrum_guided, 'retry', side_effect=retry):
            row, _ = check.trial(old['seed'])
        self.assertIs(before, check.spectrum_plan._Flow.project)
        check._verify_controls([row], [old])
        original = row['plans']['original']
        self.assertEqual(original['projected'], 12096)
        guided = row['plans']['guided']
        self.assertEqual(guided['commands'], original['commands'])
        self.assertEqual(guided['graph_steps'], original['graph_steps']+2)
        self.assertEqual(guided['packed'], 10)
        self.assertEqual(guided['projected'], original['projected']+4)
        self.assertEqual(row['plans']['wider']['projected'], 12096+32834)
        row['plans']['wider']['distance'] += 1
        with self.assertRaises(ValueError):
            check._verify_controls([row], [old])
