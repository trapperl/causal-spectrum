"""Local risk checks using constructed examples and 137 practice inputs only."""
from unittest import TestCase

import numpy as np

import allocate137 as a
import run137
import value138 as value

Q = value.Q


class Value(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = run137.weights()[0]
        episode, proxies, _ = a.inputs('practice', 0)
        cls.k, cls.x = a.study130.calibration(episode)
        cls.cmd, cls.board = a.adapt134.plan(cls.k, cls.x, cls.table, 'adaptive', proxies)

    def test_same_marginals_different_value(self):
        # Independent, equal, opposite, and weakly related fair signs.
        d = np.array([Q//2, 0, Q, Q//4], np.uint16)
        direct, joint = value._site(Q//2, Q//2, d)
        np.testing.assert_array_equal(direct, [2048]*4)
        np.testing.assert_array_equal(joint, [2048, 4096, 4096, 3072])

    def test_integer_bounds_and_extremes(self):
        choices = np.array([1, 2, 1024, 2048, 4094, 4095], np.uint16)
        direct, joint = value._site(*np.meshgrid(choices, choices, choices))
        self.assertTrue(((direct >= 0) & (direct <= Q//2)).all())
        self.assertTrue(((direct <= joint) & (joint <= Q) & (joint <= 2*direct+1)).all())
        np.testing.assert_array_equal(value._site(Q, Q, 0), [0, 0])
        with self.assertRaises(ValueError):
            value._site(Q, Q, Q)

    def test_known_partner(self):
        for b in (0, Q):
            direct, joint = value._site(1731, b, np.arange(1, Q))
            np.testing.assert_array_equal(direct, joint)

    def test_both_commands(self):
        k = np.zeros((2, 24, 24, 2), bool)
        board = np.zeros(k.shape[:-1], bool)
        board[0, :, ::4] = board[1, ::4, :] = True
        table = self.table.copy()
        table[:] = np.array([1024, 512, 2048])[:, None]
        args = k, k, table, np.arange(2), board
        expected = np.array([[1024, 512]]*2)*144
        for ref in (False, True):
            np.testing.assert_array_equal(value.scores(*args, reference=ref), expected)

    def test_fallback_consistency(self):
        maps, info, _, _ = a.decide136.candidates(self.k, self.x, self.table, reference=True)
        self.assertTrue((info['eligible'] & info['clustered']).any())
        self.assertTrue((info['eligible'] & ~info['clustered']).any())
        self.assertTrue((info['minority'] == 0).any())
        evidence = value._evidence(self.k, self.x, self.table)
        guess = value.model.couple(evidence) >= Q//2
        np.testing.assert_array_equal(guess, maps[:, 2])
        np.testing.assert_array_equal(guess & self.k, self.x)

    def test_practice_replay(self):
        args = self.k, self.x, self.table, self.cmd, self.board
        out = value.scores(*args)
        self.assertEqual(out.shape, (2, a.N))
        self.assertEqual(out.dtype, np.int64)
        self.assertTrue((out[1] > out[0]).any())
        self.assertTrue((out[1] <= 144*Q).all())
        np.testing.assert_array_equal(out, value.scores(*args, reference=True))

    def test_reject_repeated_or_incomplete_board(self):
        with self.assertRaises(ValueError):
            known = self.k | a.motion.observed_np(self.board, self.cmd)
            value.scores(known, self.x, self.table, self.cmd, self.board)
        with self.assertRaises(ValueError):
            value.scores(self.k, self.x, self.table, self.cmd, np.zeros_like(self.board))
