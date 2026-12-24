"""Post-score sensitivity check on a previously published pilot miss."""
import json
from unittest import TestCase

import numpy as np

import correction121 as check


class Correction(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads((check.FOLDER/'pilot.json').read_bytes())['result']
        w, task = next((w, task) for w in cls.r['worlds'] for task in w['tasks'][-2:]
                       if not task['scores']['log']['reached'])
        cls.task = task
        cls.s = task['scores']['log']
        cls.info, cls.keep = check._first(task)
        seed = w['seed']
        study = check.study
        prev = study.previous
        src, truth, field = prev._setting(seed, w['group'])
        graph = prev.design.frozen()
        c = prev._calibrate(seed, w['group'], graph, src, truth, field)
        routes = prev._models(graph, c, lambda b, x: prev.world.step(x, field, truth[b]))[0]['safe']
        start = prev.patches._scenes(seed, 121101, 1)[0]
        cls.planner = study.Planner(graph, routes, start)
        cls.d, cls.t = task['depth'], cls.info['step']
        cls.goal = study.horizons._execute(start, truth, field, task['requested'], cls.d)
        cls.kept = check.replay121._trace('log', cls.s, cls.d, task['requested'], {})[0]['kept']

    def test_only_one_slot_changes(self):
        old = self.kept[self.t-1]
        target = self.task['requested'] >> (self.d-self.t)
        self.assertNotIn(target, old)
        self.assertEqual(self.keep, old[:7]+[target])
        self.assertIn(self.info['log_rank'], range(9, 17))

    def test_unchanged_beam_reproduces_every_later_decision(self):
        chosen, board, history = check._finish(
            self.planner, self.goal, self.d, self.t, self.kept[self.t-1])
        self.assertEqual(history, self.kept[self.t:])
        self.assertEqual(chosen, self.s['chosen'])
        self.assertEqual(check.sha256(board).hexdigest(), self.s['prediction'])
        self.assertFalse(np.array_equal(board, self.goal))
