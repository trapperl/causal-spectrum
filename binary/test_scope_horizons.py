"""120. Training weights, honest comparison and resource checks."""
from hashlib import sha256
import json
from unittest import TestCase

import numpy as np

import scope_horizons as study
import weights120


beam = study.beam


class HorizonTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(weights120.MODEL.read_bytes())
        s = study.previous
        seed = 15400120
        cls.graph = s.design.frozen()
        src, truth, field = s._setting(seed, 'paired')
        c = s._calibrate(seed, 'paired', cls.graph, src, truth, field)
        cls.routes = s._models(cls.graph, c, lambda b, x: s.world.step(x, field, truth[b]))[0]['safe']
        cls.start = s.patches._scenes(seed, 120101, 1)[0]
        cls.goals = {d: study._execute(cls.start, truth, field, 0xB3457A16 >> (32-d), d)
                     for d in beam.DEPTHS}
        cls.planner = beam.Planner(cls.graph, cls.routes, cls.start, cls.model)

    def test_projection_drops_misleading_feature(self):
        margin = np.array([[1., -1., 0.], [1., -2., 0.], [1., -3., 0.]])
        w, _ = weights120._fit(np.ones(3), margin)
        np.testing.assert_array_equal(w, [1, 0, 0])
        with self.assertRaises(ValueError):
            weights120._fit(np.zeros(3), margin)

    def test_training_scales_are_invariant_to_units(self):
        noise = np.array([1., 2., 4.])
        gaps = np.random.default_rng(120).normal(1., 2., size=(40, 3))
        scale = np.array([5., .1, 20.])
        a = weights120._fit(noise, gaps)[0]
        b = weights120._fit(scale*noise, gaps*scale)[0]
        np.testing.assert_allclose(a, b)
        self.assertAlmostEqual(a.sum(), 1.)
        self.assertGreaterEqual(a.min(), 0.)

    def test_stored_scales_and_interpolation(self):
        for h in range(2, 33):
            eq, learned = weights120.coefficients(self.model, h)
            self.assertAlmostEqual((learned/(3*eq)).sum(), 1.)
            self.assertTrue((learned >= 0).all())
        with self.assertRaises(ValueError):
            weights120.coefficients(self.model, 1)

    def test_all_schedules_spend_the_same_total(self):
        for d, target in zip(beam.DEPTHS, (332, 1660, 4012, 7388), strict=True):
            for early in (True, False):
                sizes = beam.widths(d, early)
                self.assertEqual(len(sizes), d)
                self.assertEqual(sizes[:4], [1, 2, 4, 8])
                self.assertEqual(sizes[4], 12 if early else 8)
                self.assertEqual(sum(2*w*(d-t) for t, w in enumerate(sizes)), target)
                self.assertTrue(all(0 < b <= 2*a for a, b in zip(sizes, sizes[1:])))

    def test_cell_reference_matches_every_119_prefix(self):
        for d in (8, 24):
            goal = self.goals[d]
            word, endpoint, ref = study.previous.flow.plan(
                self.graph, self.routes, self.start, goal, d, 8)
            plan = self.planner.plan(goal, d)['cells']
            self.assertEqual(plan.word, word)
            np.testing.assert_array_equal(plan.prediction, endpoint)
            self.assertFalse(plan.prediction.flags.writeable)
            trace = sha256()
            for words in plan.kept:
                trace.update(np.asarray(words, dtype='<u8').tobytes())
            self.assertEqual(trace.hexdigest(), ref.pop('digest'))
            self.assertEqual(plan.work, ref)

    def test_sharing_cannot_exchange_prefixes(self):
        goal = self.goals[16]
        together = self.planner.plan(goal, 16)
        for k, joint in together.items():
            single = self.planner.plan(goal, 16, [k])[k]
            self.assertEqual(joint.kept, single.kept)
            np.testing.assert_array_equal(joint.prediction, single.prediction)

    def test_endpoint_tie_and_discard_are_separate(self):
        x = np.zeros_like(self.start)
        plan = beam.Plan(0, x, [[0, 1], [0, 2]], {})
        s = plan.score(x, x, 3)
        self.assertTrue(s['reached'])
        self.assertFalse(s['original'])
        self.assertEqual(s['drop'], 2)

    def test_logarithmic_score_is_finite_for_impossible_events(self):
        goal = self.goals[8] == 1
        guesses = np.array([goal, ~goal], dtype=float)
        scores = beam._criteria(guesses, goal, 7, self.model)
        self.assertTrue(np.isfinite(scores['log']).all())
        self.assertEqual(scores['log'][0], 0.)
        self.assertGreater(scores['log'][1], 0.)

    def test_world_as_unit(self):
        def trial(left, right):
            return dict(tasks=[dict(depth=h, scores=dict(a=dict(reached=u), b=dict(reached=v)))
                               for h, u, v in zip((24, 32), left, right, strict=True)])
        r = study._compare([trial([1, 1], [0, 0]), trial([0, 1], [1, 0])],
                           'a', 'b', (24, 32))
        self.assertEqual((r['wins'], r['losses'], r['ties']), (1, 0, 1))
        self.assertAlmostEqual(r['gain'], .5)
        self.assertAlmostEqual(r['se'], .5)
