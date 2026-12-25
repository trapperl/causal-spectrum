"""134. Check the switch and its observation choices on practice data only."""
from unittest import TestCase

import numpy as np

import adapt134 as a
import bridge131
import study133 as s


class Gate(TestCase):
    def test_threshold_and_both_relations(self):
        known = np.zeros((6, 24, 24, 2), bool)
        positive = np.zeros_like(known)
        for i, n in enumerate((0, 15, 16, 0, 15, 16)):
            known[i, 0, :n] = True
            positive[i, 0, :n, 0] = np.arange(n) % 2
            positive[i, 0, :n, 1] = positive[i, 0, :n, 0] ^ (i >= 3)
        flag = a.gate(known, positive)
        self.assertEqual(flag.dtype, np.bool_)
        np.testing.assert_array_equal(flag, [False, False, True, False, False, True])

    def test_even_one_contradiction_blocks_unanimity(self):
        known = np.ones((2, 24, 24, 2), bool)
        positive = np.zeros_like(known)
        positive[1, ..., 0] = True
        positive[:, -1, -1, 1] = True
        self.assertFalse(a.gate(known, positive).any())

    def test_single_direction_measurements_neither_vote_nor_veto(self):
        known = np.zeros((2, 24, 24, 2), bool)
        known[:, :, :12, 0] = True
        known[:, :, 12:, 1] = True
        known[0, :15, 0, 1] = True
        known[1, :16, 0, 1] = True
        positive = known.copy()
        np.testing.assert_array_equal(a.gate(known, positive), [False, True])


class Placement(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = bridge131.load_table()
        episode, practice = s.inputs('pilot', 0, batch=8)
        cls.k, cls.x = s.study130.calibration(episode)
        cls.proxies = practice.start, practice.commands
        cls.old = s.choose(cls.k, cls.x, cls.table, practice)
        cls.u = s.ARMS.index('uncertainty')
        cls.c = s.ARMS.index('combined')
        cls.use_u = np.array([False, False, False, True, False, False, True, True])

    def test_baselines_and_mixed_batch_match_133(self):
        np.testing.assert_array_equal(a.gate(self.k, self.x), self.use_u)
        self.assertTrue((self.old.boards[:, self.u] != self.old.boards[:, self.c]).any((1, 2)).all())
        rows = np.arange(len(self.k))
        for policy, arm in [('uncertainty', self.u), ('combined', self.c),
                            ('adaptive', np.where(self.use_u, self.u, self.c))]:
            with self.subTest(policy=policy):
                bits, boards = a.plan(self.k, self.x, self.table, policy,
                                      None if policy == 'uncertainty' else self.proxies)
                np.testing.assert_array_equal(bits, self.old.commands[rows, arm])
                np.testing.assert_array_equal(boards, self.old.boards[rows, arm])

    def test_unanimous_batch_needs_no_proxies(self):
        k, x = self.k[self.use_u], self.x[self.use_u]
        rng = np.random.default_rng(134101)
        initial = rng.bit_generator.state
        for bits, boards in (a.plan(k, x, self.table, 'adaptive', None),
                             a.question(k, x, self.table, 'adaptive', rng)):
            np.testing.assert_array_equal(bits, self.old.commands[self.use_u, self.u])
            np.testing.assert_array_equal(boards, self.old.boards[self.use_u, self.u])
        self.assertEqual(initial, rng.bit_generator.state)

    def test_draw_only_for_nonunanimous_rows(self):
        rng = np.random.default_rng(134102)
        ref = np.random.default_rng(134102)
        keep = ~self.use_u
        proxies = s.world._forecasts(ref, (int(keep.sum()), s.PROXIES))
        expected = a.plan(self.k[keep], self.x[keep], self.table, 'combined', proxies)
        bits, boards = a.question(self.k, self.x, self.table, 'adaptive', rng)
        self.assertEqual(ref.bit_generator.state, rng.bit_generator.state)
        np.testing.assert_array_equal(bits[keep], expected[0])
        np.testing.assert_array_equal(boards[keep], expected[1])
        np.testing.assert_array_equal(bits[self.use_u], self.old.commands[self.use_u, self.u])
        np.testing.assert_array_equal(boards[self.use_u], self.old.boards[self.use_u, self.u])
