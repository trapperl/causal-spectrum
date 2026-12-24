"""Selection, reference parity and observation boundaries for 121."""
import json
from unittest import TestCase

import numpy as np

import scope_disagreement as study
import weights120


class Selection(TestCase):
    def test_preserve_agreement_when_lowest_log_winner_is_shared(self):
        log = list(range(16))
        cells = [12, 10, 9, 7, 6, 5, 4, 3, 0, 1, 2, 8, 11, 13, 14, 15]
        for name, new, lost in [('one', [12], [2]), ('two', [12, 10], [2, 1]),
                                ('near', [8], [2])]:
            kept, saved, cut = study._select(name, log, cells)
            self.assertEqual(saved, new)
            self.assertEqual(cut, lost)
            self.assertEqual(set(kept), (set(log[:8])-set(lost)) | set(new))
            self.assertEqual(len(kept), 8)

    def test_order_disagreement_alone_never_spends_a_slot(self):
        log = list(range(16))
        cells = log[:8][::-1]+log[8:]
        for name in ('one', 'two', 'near'):
            self.assertEqual(study._select(name, log, cells), (log[:8], [], []))

    def test_cap_at_actual_disputes(self):
        log = list(range(16))
        cells = log[:7]+[8, 7]+log[9:]
        self.assertEqual(study._select('two', log, cells), (cells[:8], [8], [7]))
        self.assertEqual(study._select('two', [0, 1], [1, 0]), ([0, 1], [], []))

    def test_rescue_is_local_and_does_not_imply_success(self):
        a = np.zeros((2, 2), dtype=int)
        p = study.Traced(0, a, [[1, 0], [0, 1]], {}, [], [([1], [0]), ([], [])], 1)
        outcome = p.score(a, a+1, 3)
        self.assertEqual((outcome['saved'], outcome['cut'], outcome['drop']), (1, 0, 2))
        self.assertFalse(outcome['reached'])


class Planning(TestCase):
    @classmethod
    def setUpClass(cls):
        seed = 15400121
        s = study.previous
        cls.graph = s.design.frozen()
        src, truth, field = s._setting(seed, 'paired')
        c = s._calibrate(seed, 'paired', cls.graph, src, truth, field)
        cls.routes = s._models(cls.graph, c, lambda b, x: s.world.step(x, field, truth[b]))[0]['safe']
        cls.start = s.patches._scenes(seed, 121101, 1)[0]
        cls.goal = study.horizons._execute(cls.start, truth, field, 0xBAD1, 16)
        cls.planner = study.Planner(cls.graph, cls.routes, cls.start)
        cls.together = cls.planner.plan(cls.goal, 16)

    def test_each_reference_matches_120_at_every_depth(self):
        model = json.loads(weights120.MODEL.read_bytes())
        ref = study.beam.Planner(self.graph, self.routes, self.start, model)
        for k, p in ref.plan(self.goal, 16, ['cells', 'log']).items():
            current = self.together[k]
            self.assertEqual((current.kept, current.work), (p.kept, p.work))
            np.testing.assert_array_equal(current.prediction, p.prediction)

    def test_policies_are_identical_when_run_alone(self):
        for k, p in self.together.items():
            alone = self.planner.plan(self.goal, 16, [k])[k]
            self.assertEqual((alone.kept, alone.ranks, alone.changes), (p.kept, p.ranks, p.changes))
            np.testing.assert_array_equal(alone.prediction, p.prediction)

    def test_work_and_terminal_rank(self):
        for p in self.together.values():
            self.assertEqual(p.work, dict(transitions=222, estimates=1438, leaves=16))
            self.assertEqual(p.ranks[-1][0], p.ranks[-1][1])
            self.assertEqual(p.changes[-1], ([], []))
            self.assertFalse(p.prediction.flags.writeable)
            self.assertEqual([len(set(k)) for k in p.kept], [2, 4]+14*[8])

    def test_equal_scores_prefer_smallest_number(self):
        empty = self.start.copy()
        empty[empty == 1] = 0
        planner = study.Planner(self.graph, self.routes, empty)
        for p in planner.plan(empty, 8).values():
            self.assertEqual(p.word, 0)
            self.assertEqual(p.disputes, 0)
            self.assertEqual(p.kept[-1], list(range(8)))
