"""078. Plan without test simulator access, then audit public choices and rewards."""
import unittest
from unittest.mock import patch

import numpy as np

import scale_sand as s


class Planning(unittest.TestCase):
    def test_menu_covers_all_words_and_control_pairs(self):
        a = s.menu(6)
        self.assertEqual(a.shape, (24, 16))
        np.testing.assert_array_equal(a[:, ::2], 1-a[:, 1::2])
        np.testing.assert_array_equal(a, np.repeat(a[::6], 6, axis=0))
        self.assertEqual(set((np.array([8, 4, 2, 1]) @ a[::6]).tolist()), set(range(16)))
        self.assertFalse(a[:, 0].any())
        self.assertTrue(a[:, 1].all())

    def test_two_goals_only_use_terminal_grains(self):
        f = np.zeros((1, 16, 64, 64), np.uint8)
        f[0, 0, 31:55, 9:21] = 1
        f[0, 1, 31:55, 43:55] = 1
        f[0, 2] = 2
        f[0, 3, 55, 21] = 1
        r = s.rewards(f)
        self.assertEqual(r.shape, (1, 2, 16))
        self.assertEqual(r[0, 0, 0], 288)
        self.assertEqual(r[0, 1, 1], 288)
        self.assertEqual(r.sum(), 576)
        r[0, 0, 1] = 288
        selected = s.choose(r)
        self.assertEqual(selected['16'], [[0, 1]])
        self.assertEqual(selected['inverted'], [[0, 0]])

    def test_nested_plans_and_pairing_by_board(self):
        actual = np.zeros((3, 2, 16), dtype=int)
        actual[:, 0, 15] = [1, 4, 7]
        actual[:, 1, 10] = [7, 4, 1]
        pick = s.choose(actual)
        self.assertEqual(pick['16'], [[15, 10]]*3)
        self.assertEqual(pick['8'], [[0, 0]]*3)
        self.assertEqual(pick['inverted'], [[14, 11]]*3)
        stats = s._readouts(actual, pick, actual, True)
        self.assertEqual(stats['fraction_of_opportunity'], 1)
        self.assertEqual(stats['paired']['uniform']['gain'], 3.75)
        self.assertEqual(stats['paired']['uniform']['se'], 0)
        # An optimal but constant action sequence gives no evidence of using the board.
        self.assertFalse(stats['decision']['uses_board'])
        self.assertEqual(stats['alignment']['p'], 1)
        self.assertFalse(stats['decision']['passed'])
        flat = actual*0
        stats = s._readouts(flat, s.choose(flat), flat, True)
        self.assertIsNone(stats['fraction_of_opportunity'])
        self.assertFalse(stats['decision']['passed'])

    def test_choices_must_match_the_board(self):
        actual = np.zeros((16, 2, 16), dtype=int)
        for i in range(16):
            actual[i, 0, i] = 10
            actual[i, 1, 15-i] = 6
        good = s._readouts(actual, s.choose(actual), actual, True, 44)
        self.assertAlmostEqual(good['alignment']['shuffled_expectation'], .5)
        self.assertTrue(good['decision']['passed'])
        bad = s._readouts(actual, s.choose(actual[::-1]), actual, True, 44)
        self.assertFalse(bad['decision']['uses_board'])

    def test_batched_commands_and_frozen_terminal_frames(self):
        a = s.menu(1)
        boards = np.zeros((5, 64, 64), np.uint8)
        boards[:, 10, 10] = np.arange(5)%3

        def predict(initial, actions):
            frames = np.repeat(initial[None], len(actions), axis=0)
            frames[:, :, 11, 11] = actions
            return frames

        terminal, digest = s.rollout(boards, a, predict)
        self.assertFalse(terminal.flags.writeable)
        np.testing.assert_array_equal(terminal[:, :, 11, 11], np.tile(a[-1], (5, 1)))
        np.testing.assert_array_equal(terminal[:, 0, 10, 10], boards[:, 10, 10])
        with patch.object(s, 'BATCH', 1):
            self.assertEqual(s.rollout(boards, a, predict)[1], digest)

    def test_choices_before_simulation_and_audit(self):
        events = []
        offsets = s.world.hand(64)
        seed = 15170378

        class Ex:
            def select(self, x, y, count, selector_seed):
                np.testing.assert_array_equal(x[::2, :-1], x[1::2, :-1])
                self.shape = (x.shape, y.shape, count, selector_seed)
                return offsets

            def fit(self, name, x, y, groups, alphabet):
                self.layout = (name, groups[-1], alphabet)
                return self

            def predict(self, x):
                events.append('predict')
                return x[:, 128]

        original, choose = s.sand.advance, s.choose

        def sim(frame, cmd):
            events.append('sim')
            return original(frame, cmd)

        def select_plans(values):
            events.append('locked')
            self.assertFalse(values.flags.writeable)
            return choose(values)

        ex = Ex()
        with patch.dict(s.SIZES, smoke=(2, 2, 1)), patch.object(s.sand, 'advance', sim), \
                patch.object(s, 'choose', select_plans):
            result = s.run('smoke', seed, ex)
            self.assertEqual(events, ['sim']*2 + ['predict']*16 + ['locked'] + ['sim']*8)
            self.assertEqual(ex.layout, ('learned', offsets, 3))
            self.assertEqual(ex.shape, ((8192, 257), (8192,), 10, seed))
            n = result['test']
            model = dict(learned=dict(train=result['train'], score_rows=n, vote_entries=3*n,
                                      input_columns=sorted(offsets), target_bytes=[0, 1, 2]))
            log = [dict(seed=seed, rows=8192, candidates=257, selected=list(offsets))]
            s.verify('smoke', seed, result, model, log)
            self.assertIsNone(result['decision'])
            result['choices']['16'][0][0] = 1
            with self.assertRaises(ValueError):
                s.verify('smoke', seed, result, model, log)
            result['choices']['16'][0][0] = 0
            result['mean_grains']['16'] += .01
            with self.assertRaises(ValueError):
                s.verify('smoke', seed, result, model, log)
