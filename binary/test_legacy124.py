"""Check the regression harness against published 123 decisions and altered records."""
from copy import deepcopy
from unittest import TestCase

import legacy124 as audit


class Legacy(TestCase):
    @classmethod
    def setUpClass(cls):
        # Both old retries rescued this historical 16-step goal.
        w = audit._source()['worlds'][67]
        graph, routes, start, law, field = audit._prepare(w)
        planner = audit.prior.Planner(graph, routes, start, audit.prior.load_model())
        cls.cases = []
        for task in w['tasks'][:2]:
            def execute(word, d=task['depth']):
                return audit.EXECUTE(start, law, field, word, d)
            goal = execute(task['requested'])
            plans = planner.plan(goal, task['depth'], audit.POLICIES)
            cls.cases.append((task, goal, plans, execute))

    def test_historical_hit_skips_both_retries(self):
        task, goal, plans, execute = self.cases[0]
        result = audit._verify(task, goal, {'log': plans['log']}, execute)
        self.assertEqual((result['log'], result['plans'], result['updates_per_method']), (1, 1, 332))
        with self.assertRaisesRegex(ValueError, 'pass'):
            audit._verify(task, goal, plans, execute)

    def test_both_historical_rescues_and_work(self):
        row = audit._verify(*self.cases[1])
        self.assertEqual((row['log'], row['learned'], row['outcome']), (0, 1, 1))
        self.assertEqual((row['plans'], row['updates_per_method']), (3, 3320))

    def test_changed_choice_forecast_order_or_work_fails(self):
        task, goal, plans, execute = self.cases[1]
        for field in ('chosen', 'orders', 'log_orders', 'prediction', 'model_error', 'estimates'):
            bad = deepcopy(task)
            bad['scores']['outcome'][field] = None
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'search'):
                audit._verify(bad, goal, plans, execute)
        bad = deepcopy(task)
        bad['selected']['learned'] = 'log'
        with self.assertRaisesRegex(ValueError, 'selection'):
            audit._verify(bad, goal, plans, execute)
