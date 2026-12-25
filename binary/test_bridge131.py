"""131. Exercise the full CPU path without the private exports or test worlds."""
from dataclasses import replace
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import bridge131 as b
import reference129


class Vote:
    """Practice only. Exercise every menu slot in a batch of 32."""
    def decode(self, known, positive):
        return np.where(known, positive, reference129.neighbors(known, positive)).astype('f4')

    def complete(self, known, positive):
        return self.decode(known, positive) >= .5

    def rank(self, known, positive, prior, boards, bits):
        return np.arange(len(known)) % 32


class Bridge(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = b.load_table()
        cls.predict = Vote()
        cls.e = b.episode('stress', 8, 8)
        cls.k, cls.x = b.study130.calibration(cls.e)
        cls.menu = b.MENU_BASE['stress']+8
        cls.plans = b.choose(cls.k, cls.x, cls.table, cls.predict, cls.menu)

    def test_generator_and_distinct_streams(self):
        self.assertEqual(len(set(b.ROOTS.values())), 4)
        self.assertFalse(set(b.ROOTS.values()) & (set(b.world.SEEDS.values()) | set(b.study130.ROOTS.values())))
        self.assertGreaterEqual(min(np.diff(sorted(b.MENU_BASE.values()))), b.audit.BATCHES)
        for name in b.PRACTICE:
            episode = b.episode(name, 9, 4)
            with patch.dict(b.world.SEEDS, {name: b.ROOTS[name]}):
                original = b.world.episode(name, 9, 4)
            for k in vars(episode):
                np.testing.assert_array_equal(getattr(episode, k), getattr(original, k))
        with self.assertRaises(ValueError):
            b.episode('stress', b.audit.BATCHES)

    def test_blind_before_reply(self):
        changed = replace(self.e, labels=self.e.labels ^ ~self.k, start=~self.e.start,
                          commands=1-self.e.commands, boards=self.e.boards.copy())
        changed.boards[:, 4] = False
        k, x = b.study130.calibration(changed)
        with patch.object(b.motion, 'step_np', side_effect=AssertionError('Early answer')):
            other = b.choose(k, x, self.table, self.predict, self.menu)
        np.testing.assert_array_equal(other.commands, self.plans.commands)
        np.testing.assert_array_equal(other.boards, self.plans.boards)

    def test_exact_menu_and_crossed_controls(self):
        boards, bits, options = b.menu129.make_np(self.k, self.predict.decode(self.k, self.x),
                                                 'smoke', self.menu)
        r = np.arange(len(self.k))
        for j, column in [(1, options['variance']), (2, r)]:
            np.testing.assert_array_equal(self.plans.boards[:, j], boards[r, column])
            np.testing.assert_array_equal(self.plans.commands[:, j], bits[r, column])
        table = b.study130.questions(self.k, self.x, self.table)
        np.testing.assert_array_equal(self.plans.boards[:, 4], table.boards[:, 2])
        np.testing.assert_array_equal(self.plans.commands[:, 4], table.commands[:, 2])
        row = b.evaluate(self.e, self.table, self.predict, self.menu)
        np.testing.assert_array_equal(row['same_board'][:, 6], True)
        np.testing.assert_array_equal(row['new_links'], 144)
        # Direct 130 replay for both stand-in controls and the full table baseline.
        values = b.study130.evaluate(self.e, self.table)[0]
        for new, old in [('table', 'forest'), ('parity', 'vote'), ('table_board_neural', 'forest_vote')]:
            for key in ('errors', 'last', 'link_errors'):
                np.testing.assert_array_equal(row[key][:, b.audit.ARMS.index(new)],
                    values[:, b.study130.ARMS.index(old), b.study130.METRICS.index(key)])

    def test_one_answer_per_question(self):
        p = self.plans
        replies = b.motion.step_np(p.boards, self.e.labels[:, None], p.commands)
        maps, placed, _ = b.complete(self.k, self.x, self.table, self.predict, p, replies)
        altered = replies.copy()
        altered[:, 0] = b.motion.step_np(p.boards[:, 0], ~self.e.labels, p.commands[:, 0])
        other, _, _ = b.complete(self.k, self.x, self.table, self.predict, p, altered)
        for i, j in enumerate(b.ORDER):
            if j == 0:
                np.testing.assert_array_equal((maps[:, i] ^ other[:, i]) & placed[:, j], placed[:, j])
            else:
                np.testing.assert_array_equal(maps[:, i], other[:, i])

    def test_invalid_predictions(self):
        for method, bad in [('decode', np.full(self.k.shape, np.nan, 'f4')),
                            ('rank', np.full(len(self.k), 32))]:
            with patch.object(self.predict, method, return_value=bad), self.assertRaises(ValueError):
                b.choose(self.k, self.x, self.table, self.predict, self.menu)
        with patch.object(b, 'TABLE_SHA', '0'*64), self.assertRaises(ValueError):
            b.load_table()

    def test_exact_reference_and_private_grouping(self):
        e = self.e
        maps = np.stack((e.labels, ~e.labels, np.roll(e.labels, 1, axis=1)), axis=1)
        ref = reference129.rollouts(e.start[:, None], e.commands[:, None], e.labels, maps)
        measured = b.score(e, maps)
        for key in ('errors', 'last'):
            np.testing.assert_array_equal(measured[key], ref[key][..., 0])
        np.testing.assert_array_equal(measured['errors'][:, 0], 0)
        np.testing.assert_array_equal(measured['global_pair'], False)

    def test_complete_practice_transcript(self):
        digest = sha256()
        for name in b.PRACTICE:
            b.evaluate(b.episode(name, 0), self.table, self.predict, b.MENU_BASE[name], digest)
        self.assertEqual(digest.hexdigest(),
                         '5d30a9e012974b52396651cf5642b7e53076ebd31145066b9492fb4a8c5dd50a')
