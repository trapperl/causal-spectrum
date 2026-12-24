"""Recheck the supplementary ranking comparison and chart on the 120 pilot."""
from unittest import TestCase
from xml.etree import ElementTree
import json

import numpy as np

import choices120 as diagnostic
import plot120


class Diagnostics(TestCase):
    def setUp(self):
        self.record = json.loads((diagnostic.ROOT/'pilot.json').read_bytes())

    def test_first_loss_replay_and_tampering(self):
        s = diagnostic.study.previous
        w, task = next((w, t) for w in self.record['result']['worlds']
                       for t in w['tasks'] if t['scores']['cells']['drop'])
        _, law, field = s._setting(w['seed'], w['group'])
        routes = np.stack([s.design.indices(t, field) for t in law])
        start = s.patches._scenes(w['seed'], 120101, 1)[0]
        goal = diagnostic.study._execute(start, law, field, task['requested'], task['depth'])
        model = json.loads(diagnostic.study.MODEL.read_bytes())
        planner = diagnostic.study.beam.Planner(s.design.frozen(), routes, start, model)
        r = diagnostic._rerank(planner, task, goal, 'cells')
        self.assertGreater(r['ranks']['cells'], 8)
        task['scores']['cells']['kept'][r['step']-1].reverse()
        with self.assertRaises(ValueError):
            diagnostic._rerank(planner, task, goal, 'cells')

    def test_figure_uses_horizons_and_checks_loss_range(self):
        svg = ElementTree.fromstring(plot120.render(self.record))
        self.assertIn('Exact goals', svg.find('{*}title').text)
        self.record['result']['worlds'][0]['tasks'][0]['scores']['early']['drop'] = 9
        with self.assertRaises(ValueError):
            plot120.render(self.record)
