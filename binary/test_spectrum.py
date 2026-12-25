"""Public session API with reset replies from the independent 126 simulator."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import read130
import spectrum as cs
import world126


Y, X = np.indices((24, 24))
RELATION = (Y + 2*X) % 5 < 2
BASE = (X*7 + Y*3) % 13 < 6
TARGET = np.stack((BASE, BASE ^ RELATION), axis=-1)


def stripe(cmd, phase):
    return (Y if cmd else X) % 4 == phase


def step(links, board, cmd):
    return world126.step(board[None].astype('u1'), links[None], cmd)[0]


def observe(world, links, cmd, phase):
    board = stripe(cmd, phase)
    return world.observe(cmd, board, step(links, board, cmd))


def packet(relation):
    # The sender has different directions, sharing only the proposed relation.
    sender = cs.World()
    links = np.stack((~BASE, ~BASE ^ relation), axis=-1)
    for cmd in (0, 1):
        for phase in range(4):
            observe(sender, links, cmd, phase)
    return sender.export_rule()


class Session(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.good = packet(RELATION)
        cls.bad = packet(RELATION ^ ((Y == 7) & (X == 1)))

    def setUp(self):
        self.book = cs.Memory()
        self.w = self.book.world('target')
        for phase in range(4):
            self.assertEqual(observe(self.w, TARGET, 0, phase), 144)

    def test_direct_learning_and_replay(self):
        for _ in range(4):
            cmd, board = self.w.next_probe()
            self.assertEqual(cmd, 1)
            self.assertTrue(read130.legal(board.T).all())
            reply = step(TARGET, board, cmd)
            self.assertEqual(self.w.observe(cmd, board, reply), 144)
            self.assertEqual(self.w.observe(cmd, board, reply), 0)
        self.assertIsNone(self.w.next_probe())
        self.assertEqual(self.w.export_rule(), self.good)
        snap = self.w.resolve()
        self.assertTrue(snap.measured.all())
        np.testing.assert_array_equal(snap.links, TARGET)
        self.assertIsNone(snap.rule_id)

    def test_ambiguous_then_targeted(self):
        good = self.w.offer(self.good)
        bad = self.w.offer(self.bad)
        observe(self.w, TARGET, 1, 0)
        self.assertEqual(self.w.status()['conflicts'], {good: 0, bad: 0})
        with self.assertRaises(cs.NeedObservation):
            self.w.resolve(allow_transfer=True)
        cmd, board = self.w.next_probe(allow_transfer=True)
        self.assertEqual(cmd, 1)
        np.testing.assert_array_equal(board, stripe(1, 3))
        self.w.observe(cmd, board, step(TARGET, board, cmd))
        self.assertEqual(self.w.status()['conflicts'], {good: 0, bad: 1})
        self.assertEqual(self.w.resolve(allow_transfer=True).rule_id, good)

    def test_requires_anchor_and_paired_signs(self):
        self.w.offer(self.good)
        with self.assertRaises(cs.NeedObservation):
            self.w.resolve(allow_transfer=True)
        other = self.book.world('partial')
        other.offer(self.good)
        for cmd in (0, 1):
            for phase in (0, 1):
                observe(other, TARGET, cmd, phase)
        self.assertEqual(other.status()['paired'], 144)
        with self.assertRaises(cs.NeedObservation):
            other.resolve(allow_transfer=True)

    def test_conditional_never_becomes_direct(self):
        key = self.w.offer(self.good)
        self.assertEqual(self.w.offer(self.good), key)
        observe(self.w, TARGET, 1, 0)
        state = self.w.status()
        self.assertEqual((state['measured'], state['conditional'], state['unknown']), (720, 432, 0))
        self.assertIsNone(self.w.next_probe(allow_transfer=True))
        self.assertIsNotNone(self.w.next_probe())
        with self.assertRaises(cs.NeedObservation):
            self.w.resolve()
        snap = self.w.resolve(allow_transfer=True)
        np.testing.assert_array_equal(snap.links, TARGET)
        np.testing.assert_array_equal(snap.measured[..., 1], stripe(1, 0))
        with self.assertRaises(cs.NeedObservation):
            self.w.export_rule()

    def test_later_observation_invalidates_false_transfer(self):
        bad = self.w.offer(self.bad)
        observe(self.w, TARGET, 1, 0)
        guess = self.w.resolve(allow_transfer=True)
        self.assertNotEqual(guess.links[7, 1, 1], TARGET[7, 1, 1])
        observe(self.w, TARGET, 1, 3)
        self.assertEqual(self.w.status()['conflicts'][bad], 1)
        with self.assertRaises(cs.NeedObservation):
            self.w.resolve(allow_transfer=True)
        for phase in (1, 2):
            observe(self.w, TARGET, 1, phase)
        np.testing.assert_array_equal(self.w.resolve().links, TARGET)

    def test_isolated_restart_and_withdrawal(self):
        key = self.w.offer(self.good)
        observe(self.w, TARGET, 1, 0)
        other = self.book.world('old')
        observe(other, ~TARGET, 1, 2)
        previous = other.observations()
        data = self.book.dumps()
        restored = cs.Memory.loads(data)
        self.assertEqual(restored.dumps(), data)
        w = restored.world('target')
        self.assertEqual(w.status(), self.w.status())
        np.testing.assert_array_equal(w.resolve(allow_transfer=True).links, TARGET)
        w.withdraw(key)
        self.assertEqual(w.status()['unknown'], 432)
        np.testing.assert_array_equal(w.observations(), self.w.observations())
        np.testing.assert_array_equal(restored.world('old').observations(), previous)
        with self.assertRaises(cs.NeedObservation):
            w.resolve(allow_transfer=True)

    def test_contradiction_and_invalid_input_are_atomic(self):
        board = stripe(1, 0)
        observe(self.w, TARGET, 1, 0)
        mixed = stripe(1, 1)
        mixed[1], mixed[0] = False, True
        old = self.book.dumps()
        wrong = step(~TARGET, mixed, 1)
        self.assertTrue(read130.legal(mixed.T).all())
        for args in [(1, mixed, wrong), (1, board, ~board), (2, board, board),
                     (1, board.astype(float), board), (1, board[:-1], board),
                     (1, board, 2*board), (1, ~board, board)]:
            with self.assertRaises(ValueError):
                self.w.observe(*args)
            self.assertEqual(self.book.dumps(), old)
        for action, blob in [(self.w.offer, self.good), (cs.Memory.loads, old)]:
            with self.assertRaises(ValueError):
                action(blob[:-1]+bytes([blob[-1]^1]))
        self.assertEqual(self.book.dumps(), old)

    def test_forecast_and_plan_without_simulator(self):
        self.w.offer(self.good)
        observe(self.w, TARGET, 1, 0)
        snap = self.w.resolve(allow_transfer=True)
        start = (X+Y*7) % 11 < 3
        commands = (0, 1, 1, 0)*8
        truth = [start]
        for cmd in commands:
            truth.append(step(TARGET, truth[-1], cmd))
        with patch.object(world126, 'step', side_effect=AssertionError('Simulator leaked')):
            np.testing.assert_array_equal(snap.forecast(start, commands), truth[1:])
            self.assertEqual(snap.forecast(start, []).shape, (0, 24, 24))
            plan = snap.plan(start, truth[4], 4)
            self.assertTrue(plan.exact)
            np.testing.assert_array_equal(snap.forecast(start, plan.commands)[-1], truth[4])
