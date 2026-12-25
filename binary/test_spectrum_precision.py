"""Cross-check the arithmetic references without opening competition worlds."""
from unittest import TestCase

import numpy as np

import spectrum_check
import spectrum_demo as demo
import spectrum_guided as guided
import spectrum_plan as beam
import spectrum_precision as audit
import world126


class Precision(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.links, cls.model, _ = spectrum_check._layout(32640100, False)
        cls.start, word = demo._challenge(32640100, 20)
        cls.goal = demo._replay(cls.links, cls.start, word)[-1]

    def test_tables_and_graph(self):
        self.assertEqual(audit.audit_tables(),
                         dict(log_costs=4097, smoothed_costs=65, local_patterns=2048))

    def test_float_scatter(self):
        boards = np.stack((self.start, self.goal, ~self.goal)).astype('u1')
        flow = beam._Flow(self.links)
        a, b = [world126.step(boards, self.links, bit).reshape(3, -1) for bit in (0, 1)]
        np.testing.assert_array_equal(audit.project(flow, boards, 0, (0,)), a)
        np.testing.assert_array_equal(audit.project(flow, boards, 1), (a+b)/2)
        predicted = audit.project(flow, boards, 26, (1, 0, 0, 1, 1, 0))
        np.testing.assert_allclose(predicted.sum(1), boards.sum((1, 2)), rtol=0, atol=1e-10)
        self.assertTrue((predicted >= -1e-12).all() and (predicted <= 1+1e-12).all())

    def test_packed_and_real_score(self):
        audit.packed_replay(self.links, self.start, self.goal)
        empty = np.zeros_like(self.start)
        states = np.zeros((576, 2), dtype='u8')
        states[:, 1] = guided.FULL
        ideal, worst = audit.score(states, empty)
        self.assertAlmostEqual(ideal, -576*64*np.log2(129/130))
        self.assertAlmostEqual(worst, 576*(192+64*np.log2(130)))

    def test_reference_restores_production(self):
        routines = (beam._Flow.project, guided._score, guided._rank_endings, beam._COST)
        precise = audit.reference(self.model, self.start, self.goal)
        for old, new in zip(routines, (beam._Flow.project, guided._score, guided._rank_endings,
                                       beam._COST), strict=True):
            self.assertIs(old, new)
        np.testing.assert_array_equal(precise[-1].end, self.goal)
