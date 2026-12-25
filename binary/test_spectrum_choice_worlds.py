"""Evidence conditions use only the earlier planning development seeds."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import spectrum
import spectrum_choice_worlds as worlds
import spectrum_demo as demo
import world126


SEED = 32640100


class ChoiceWorlds(TestCase):
    def test_same_hidden_challenge_and_measured_evidence(self):
        target = demo._layout(SEED, 3)
        start, commands = demo._challenge(SEED, 20)
        goal = demo._replay(target, start, commands)[-1]
        for kind in worlds.KINDS:
            with patch.object(world126, 'predict', side_effect=AssertionError('Planner used')):
                book, real, x, y, boards = worlds.setup(SEED, kind)
            np.testing.assert_array_equal(real, target)
            np.testing.assert_array_equal(x, start)
            np.testing.assert_array_equal(y, goal)
            known, readings = book.world('target').observations()
            self.assertTrue(known[..., 0].all())
            phases = np.indices((24, 24))[0] % 4
            np.testing.assert_array_equal(known[..., 1], phases < (3 if kind == 'missing' else 1))
            np.testing.assert_array_equal(readings, known & target)
            self.assertEqual(boards, 7 if kind == 'missing' else 5)
            self.assertEqual(int(known.sum()), boards*144)
            self.assertEqual(book.dumps(), spectrum.Memory.loads(book.dumps()).dumps())

    def test_single_packet_errors_are_hidden_until_a_real_reply(self):
        errors = []
        for kind, expected in [('valid', 0), ('exception', 1), ('broken', 6)]:
            book, real, _, _, _ = worlds.setup(SEED, kind)
            w = book.world('target')
            state = w.status()
            self.assertEqual(state['conditional'], 432)
            self.assertEqual(state['conflicts'], {state['rule_id']: 0})
            snap = w.resolve(allow_transfer=True)
            wrong = snap.links != real
            self.assertEqual(int(wrong.sum()), expected)
            self.assertFalse((wrong & snap.measured).any())
            errors.append(wrong)
            if expected:
                y, _, cmd = np.argwhere(wrong)[0]
                board = np.indices((24, 24))[0] % 4 == y % 4
                w.observe(cmd, board, worlds.reply(real, cmd, board))
                self.assertIsNone(w.status()['rule_id'])
        self.assertFalse((errors[1] & ~errors[2]).any())

    def test_rivals_learn_independently_and_can_arrive_in_either_order(self):
        positions = set()
        for seed in (SEED, SEED+1):
            valid = worlds.setup(seed, 'valid')[0].world('target').status()['rule_id']
            other = worlds.setup(seed, 'exception')[0].world('target').status()['rule_id']
            with patch.object(demo, '_learn', wraps=demo._learn) as learn:
                book, actual, _, _, _ = worlds.setup(seed, 'rivals')
            self.assertEqual(learn.call_count, 2)
            a, b = learn.call_args_list
            self.assertIsNot(a.args[0], b.args[0])
            self.assertFalse(np.array_equal(a.args[1][..., 0], b.args[1][..., 0]))
            w = book.world('target')
            state = w.status()
            self.assertEqual(state['conflicts'], {valid: 0, other: 0})
            self.assertIsNone(state['rule_id'])
            positions.add(list(state['conflicts']).index(valid))
            cmd, board = w.next_probe(allow_transfer=True)
            w.observe(cmd, board, worlds.reply(actual, cmd, board))
            self.assertEqual(w.status()['rule_id'], valid)
            np.testing.assert_array_equal(w.resolve(allow_transfer=True).links, actual)
        self.assertEqual(positions, {0, 1})

    def test_no_sender_requires_one_more_stripe(self):
        book, actual, _, _, _ = worlds.setup(SEED, 'missing')
        w = book.world('target')
        self.assertFalse(w.status()['conflicts'])
        with self.assertRaises(spectrum.NeedObservation):
            w.resolve(allow_transfer=True)
        cmd, board = w.next_probe()
        self.assertEqual(cmd, 1)
        np.testing.assert_array_equal(board, np.indices((24, 24))[0] % 4 == 3)
        w.observe(cmd, board, worlds.reply(actual, cmd, board))
        np.testing.assert_array_equal(w.resolve().links, actual)

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            worlds.setup(SEED, 'other')
        actual = demo._layout(SEED, 3)
        for cmd, board in [(2, actual[..., 0]), (1, actual), (0, actual[..., 1]+2)]:
            with self.assertRaises(ValueError):
                worlds.reply(actual, cmd, board)
