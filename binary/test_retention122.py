"""Retention checks on the archived 121 development record only."""
from dataclasses import replace
import json
from unittest import TestCase

import numpy as np

import retention122 as check


class Control(check.old.Planner):
    """The second policy is a stand-in for testing the retention harness."""

    def __init__(self, graph, routes, start, model):
        super().__init__(graph, routes, start)

    def plan(self, goal, depth, policies):
        if list(policies) != ['log', 'learned']:
            raise ValueError('Expected both planning policies')
        plans = super().plan(goal, depth, ['log', 'cells'])
        return dict(log=plans['log'], learned=plans['cells'])


class Retention(TestCase):
    @classmethod
    def setUpClass(cls):
        source = check.FOLDER.parent/'121-disagreement'/'pilot.json'
        cls.row = json.loads(source.read_bytes())['result']['worlds'][0]
        cls.graph = check.previous.design.frozen()

    def test_preserved_does_not_require_an_identical_second_policy(self):
        counts = check._check_world(self.row, self.graph, Control, None)
        for key in ('identical_paths', 'exact_before', 'exact_after'):
            self.assertEqual(counts[key], 2)
        self.assertEqual(counts['lost_paths'], 0)
        self.assertEqual(counts['identical_log'], 1)

    def test_observations_must_match_not_only_final_routes(self):
        with self.assertRaisesRegex(ValueError, 'Calibration'):
            check._check_world(dict(self.row, measurements='bad'), self.graph, Control, None)

    def test_trace_budget_and_prediction_are_part_of_retention(self):
        plan = check.old.beam.Plan(1, np.array([0, 1]), [[0, 1], [1]], {'leaves': 2})
        for other in [replace(plan, word=0), replace(plan, kept=[[1, 0], [1]]),
                      replace(plan, work={'leaves': 4}), replace(plan, prediction=np.array([1, 0]))]:
            self.assertFalse(check._same_plan(plan, other))

    def test_reject_route_mutation_even_if_log_already_chose(self):
        class Broken(Control):
            def plan(self, *args):
                plans = super().plan(*args)
                self.routes[0, 0] ^= 1
                return plans

        with self.assertRaisesRegex(ValueError, 'modified'):
            check._check_world(self.row, self.graph, Broken, None)
