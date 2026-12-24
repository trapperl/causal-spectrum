from unittest import TestCase
from unittest.mock import patch

import numpy as np

import scope_consistency as c
import stencil_world as world


KNOWN = ((1, 0), (1, 1))


class Consistency(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = c.design.frozen()

    def view(self, field, truth, known=KNOWN, bit=0):
        x = c.questions.four_boards(known)
        y = world.step(x, field, truth)
        return c.inspect(self.graph, bit, known, x, y)

    def test_unexplained_departure_at_seam(self):
        field = np.zeros((48, 48), 'u1')
        field[-1, -1] = 2
        truth = KNOWN + ((0, 1),)
        v = self.view(field, truth)
        site, reason = c.localize(v)
        self.assertEqual((site, reason), (2303, 'departure'))
        self.assertEqual(c.infer_one(v), (0, 1))
        self.assertEqual(c.questions.ask(site, lambda x: world.step(x, field, truth)), (0, 1))
        self.assertEqual(c.solve([v], [truth], [(site, KNOWN[0])]), (None, 0))

    def test_concealed_blockage_and_silent_alias(self):
        # The first color is split between rows 23 and 24. At (23, 0)
        # both familiar targets are empty, but (23, 3) holds a grain.
        field = np.zeros((48, 48), 'u1')
        field[23, 0] = 2
        truth = KNOWN + ((0, 3),)
        v = self.view(field, truth)
        self.assertEqual(c.localize(v), (23*48, 'stationary'))
        self.assertIsNone(c.infer_one(v))
        self.assertEqual(c.questions.ask(23*48, lambda x: world.step(x, field, truth)), (0, 3))

        # Elsewhere the old and the hidden destination can both be blocked.
        field[23, 0], field[10, 1] = 0, 2
        v = self.view(field, truth)
        np.testing.assert_array_equal(v.y, world.step(v.x, np.zeros_like(field), truth))
        self.assertEqual(c.localize(v), (None, 'consistent'))
        i = 10*48+1
        self.assertTrue(v.accepted[i])
        self.assertNotEqual(v.routes[i], 10*48+4)
        support, _ = c.solve([v], [truth], [None])
        np.testing.assert_array_equal(support[0][:, i], [True, False, True])

    def test_stationary_rival_can_use_a_known_link(self):
        # Two competing grains at (23, 0) and (23, 3) both target (24, 0).
        # The row-major suspect is the familiar sender.
        field = np.zeros((48, 48), 'u1')
        field[23, 3] = 2
        truth = KNOWN + ((1, -3),)
        v = self.view(field, truth)
        site, reason = c.localize(v)
        self.assertEqual((site, reason), (23*48, 'stationary'))
        self.assertIsNone(c.infer_one(v))
        answer = c.questions.ask(site, lambda x: world.step(x, field, truth))
        self.assertEqual(answer, KNOWN[0])
        self.assertEqual(c.solve([v], [KNOWN], [(site, answer)]), (None, 0))
        support, _ = c.solve([v], [truth], [(site, answer)])
        self.assertTrue(support[0][2, site+3])

    def test_shared_partition_resolves_a_replay_equivalent_guess(self):
        field = np.zeros((48, 48), 'u1')
        field[23, 0] = field[10, 1] = 2
        field[9, 4] = 1
        first, second = KNOWN + ((0, 3),), ((1, 0), (1, 1), (1, -1))
        views = [self.view(field, first), self.view(field, second, tuple(sorted(second)), 1)]
        site, _ = c.localize(views[0])
        answer = c.questions.ask(site, lambda x: world.step(x, field, first))
        # Sorting independently hides the original correspondence.
        orders = [tuple(sorted(KNOWN + (answer,))), tuple(sorted(second))]
        pins = [(site, answer), None]
        with patch.object(world, 'step', side_effect=AssertionError), \
                patch.object(c.questions, 'four_boards', side_effect=AssertionError):
            single, _ = c.repair(self.graph, views, orders, pins, paired=False)
            paired, count = c.repair(self.graph, views, orders, pins)
        idx, certain, errors = single[0]
        self.assertEqual(errors, 0)
        self.assertFalse(certain[10*48+1])
        self.assertNotEqual(idx[10*48+1], 10*48+4)
        self.assertEqual(count, 1)
        for result, truth in zip(paired, (first, second), strict=True):
            idx, certain, errors = result
            self.assertTrue(certain.all())
            self.assertEqual(errors, 0)
            np.testing.assert_array_equal(idx, c.design.indices(truth, field))

    def test_propagation_preserves_every_actual_link_on_random_fields(self):
        rng = np.random.default_rng(712)
        for seed in range(10):
            field = rng.integers(3, size=(48, 48), dtype='u1')
            truth = world.draw(seed)
            views = [self.view(field, offsets, offsets[:2], bit)
                     for bit, offsets in enumerate(truth)]
            orders = [tuple(sorted(offsets)) for offsets in truth]
            sites = rng.integers(48*48, size=2)
            pins = [(i, offsets[field.flat[i]]) for i, offsets in zip(sites, truth, strict=True)]
            for selected in ([0], [1], [0, 1]):
                support, count = c.solve([views[j] for j in selected],
                                         [orders[j] for j in selected], [pins[j] for j in selected])
                self.assertGreater(count, 0)
                for mask, j in zip(support, selected, strict=True):
                    labels = np.array([orders[j].index(d) for d in truth[j]])[field.ravel()]
                    self.assertTrue(mask[labels, np.arange(48*48)].all())
                    self.assertEqual(mask[:, sites[j]].sum(), 1)
