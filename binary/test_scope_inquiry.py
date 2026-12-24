import copy
import unittest
from unittest.mock import patch

import numpy as np

import replay_inquiry114 as replay
import scope_inquiry as study
import scope_questions as q


class Questions(unittest.TestCase):
    def test_candidates_against_independent_intersections(self):
        for bit, offsets in enumerate(study.world.draw(987)):
            field = study.source_field(987, 2)
            x = study.patches._scenes(987, 114002+bit, 8)
            y = study.world.step(x, field, offsets)
            for n in (1, 4, 8):
                possible = q.candidates(x[:n], y[:n])
                direct, mask, _ = replay.infer(x[:n].reshape(n, -1), y[:n].reshape(n, -1))
                np.testing.assert_equal(possible.T, mask)
                ids = np.array([q.WINDOW.index(d) for d in offsets])[field.ravel()]
                self.assertTrue(possible[ids, np.arange(q.N*q.N)].all())
                known, _, choice = q.choose(possible, (x[:n] == 1).any(0).ravel(),
                                            np.random.default_rng(17))
                self.assertEqual(direct['passive'], study._pairs(known))
                self.assertEqual(choice['site'], direct['site'])

    def test_staying_excludes_new_arrival_but_not_collision_or_blocker(self):
        x = np.zeros((1, 48, 48), 'u1')
        x[0, 0, [0, 2, 4, 6]] = 1
        x[0, 1, 6] = 2
        field = np.zeros((48, 48), 'u1')
        field[0, [2, 4, 6]] = [1, 2, 2]
        offsets = ((1, 1), (1, -1), (1, 0))
        y = study.world.step(x, field, offsets)
        possible = q.candidates(x, y)
        self.assertTrue(possible[q.WINDOW.index((1, 1)), 0])
        self.assertTrue(possible[q.WINDOW.index((1, 0)), 6])
        self.assertFalse(possible[q.WINDOW.index((1, 4)), 0])
        self.assertTrue(possible[q.WINDOW.index((1, 0)), 4])
        self.assertTrue(possible[:, 3].all())

    def test_selects_largest_unexplained_set_and_avoids_unseen_sites(self):
        possible = np.zeros((len(q.WINDOW), 5), bool)
        possible[0, 0] = True
        possible[:12, 1] = True       # Wide but still consistent with direction 0.
        possible[1:3, 2] = True
        possible[2:7, 3] = True
        possible[:, 4] = True
        known, pooled, entry = q.choose(possible, np.arange(5) != 4, np.random.default_rng(9))
        self.assertEqual(known, (q.WINDOW[0],))
        self.assertEqual(pooled, q.WINDOW[2])
        self.assertEqual((entry['choices'], entry['site'], entry['width']), (2, 3, 5))
        self.assertIn(entry['random_site'], (1, 2, 3))
        possible[:, 3] = False
        with self.assertRaises(ValueError):
            q.choose(possible, np.ones(5, bool), np.random.default_rng(9))

    def test_isolation_decodes_both_seams_and_silence_costs_nothing(self):
        def observe(x):
            self.assertEqual(x.sum(), 1)
            return np.roll(x, (-6, 5), axis=(0, 1))
        self.assertEqual(q.ask(47, observe), (-6, 5))
        self.assertIsNone(q.ask(None, lambda x: self.fail('unexpected query')))
        with self.assertRaises(ValueError):
            q.ask(47, lambda x: x)
        with self.assertRaises(ValueError):
            q.ask(47, lambda x: np.zeros_like(x))

    def test_an_unoccupied_missing_material_can_be_invisible(self):
        x = np.zeros((8, 48, 48), 'u1')
        x[:, 10, 10] = 1
        field = np.zeros_like(x[0])
        field[0, 0] = 1
        y = study.world.step(x, field, ((1, 0), (-2, 1)))
        found, a = study.learn(x, y, lambda _: self.fail('unexpected query'),
                               np.random.default_rng(8))
        self.assertEqual(found['active'], ((1, 0),))
        self.assertIsNone(a['site'])

    def test_no_known_directions_and_no_occupied_sites(self):
        x = np.zeros((8, 48, 48), 'u1')
        found, a = study.learn(x, x, lambda _: self.fail('unexpected query'),
                               np.random.default_rng(8))
        self.assertEqual(found['active'], ())
        self.assertEqual(a['choices'], 0)
        self.assertIsNone(a['site'])
        self.assertIsNone(replay.infer(x.reshape(8, -1), x.reshape(8, -1))[0]['site'])

    def test_missing_link_can_have_a_unique_wrong_signature(self):
        graph = study.design.frozen()
        candidates = ((1, 0), (1, 1))
        x = q.four_boards(candidates)
        field = np.zeros((48, 48), 'u1')
        y = study.world.step(x, field, ((2, 0),))
        idx, accepted = q.decode(graph, 1, candidates, x, y)
        actual = study.design.indices([(2, 0)], field)
        self.assertTrue(((idx != actual) & accepted).any())
        labels, uncertain = study.design.decode(graph, x, y, candidates, 1)
        np.testing.assert_equal(study.design.indices(candidates, labels), idx)
        self.assertEqual(uncertain, int((~accepted).sum()))

    def test_fixed_budget_and_coverage_for_different_sets(self):
        for offsets in ((), ((-6, 4),), ((1, 0), (1, 1)),
                        ((1, -1), (1, 0), (1, 1)), ((-6, -6), (-6, -2), (-6, 6))):
            x = q.four_boards(offsets)
            self.assertEqual(x.shape, (4, 48, 48))
            self.assertTrue((x.sum(0) == 1).all())
            self.assertGreater(x.sum((1, 2)).min(), 0)
            if offsets:
                arrivals = sum(np.roll(x, d, axis=(1, 2)) for d in offsets)
                self.assertEqual(arrivals.max(), 1)

    def test_decisions_precede_queries_and_no_target_revelation(self):
        seed = 15400114
        x = study.patches._scenes(seed, 114002, 8)
        field = study.source_field(seed, 1)
        offsets = study.world.draw(seed)[0]
        y = study.world.step(x, field, offsets)
        calls = []
        def observe(before):
            calls.append(int(np.flatnonzero(before)[0]))
            return study.world.step(before, field, offsets)
        with patch.object(study.world, 'draw', side_effect=AssertionError), \
                patch.object(study.patches, '_field', side_effect=AssertionError):
            found, a = study.learn(x, y, observe, np.random.default_rng(9))
        self.assertEqual(calls, [a['site'], a['random_site']])
        self.assertEqual(len(found['active']), len(found['passive'])+1)
        self.assertNotIn('supplied', found)

    def test_trial_order_and_controls(self):
        calls = []
        forecast, score = study.stencil.forecast, study.world.score
        def lock(*args):
            calls.append('lock')
            with patch.object(study.world, 'step', side_effect=AssertionError):
                return forecast(*args)
        def reveal(*args):
            calls.append('score')
            return score(*args)
        with patch.object(study.stencil, 'forecast', side_effect=lock), \
                patch.object(study.world, 'score', side_effect=reveal), \
                patch.object(study.patches, '_fit', side_effect=AssertionError):
            w = study._trial(15400114, 1, study.design.frozen())
        self.assertEqual(calls, ['lock']*len(study.METHODS)+['score'])
        self.assertEqual(w['source_rare'], 1)
        self.assertEqual(w['mistakes'][-1], 0)
        self.assertGreater(w['mistakes'][study.METHODS.index('fixed')], 0)

    def test_replay_rejects_changed_query_even_with_new_digest(self):
        r = study.run(15400114, True)
        self.assertEqual(r['rare']['scores']['active']['transitions'],
                         r['rare']['scores']['random']['transitions'])
        changed = copy.deepcopy(r)
        changed['worlds'][0]['actions'][0]['site'] = None
        changed['digest'] = study.shared_run.digest(changed['worlds'])
        with self.assertRaises(ValueError):
            study.verify(changed)
