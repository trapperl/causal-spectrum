"""Sparse parallel gameplay checks with a synthetic single-tic game."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from .arena144 import Arena, trial
from .engine import Engine, PCM_SHAPE, RGB_SHAPE


GO, USE = ("MOVE_FORWARD",), ("USE",)


class Game:
    def __init__(self, end=None, reward=1):
        self.end, self.reward = end, reward
        self.screen_buffer = np.zeros(RGB_SHAPE, np.uint8)
        self.audio_buffer = np.zeros(PCM_SHAPE, np.int16)
        self.frames = []
        self.tick = 0

    def set_seed(self, seed):
        self.seed = seed

    def new_episode(self):
        self.tick = 0

    def get_state(self):
        self.frames.append(self.tick)
        self.screen_buffer.fill(self.tick % 255)
        return self

    def make_action(self, keys, count):
        assert count == 1
        self.tick += 1
        self.keys = keys

    def get_episode_time(self):
        return self.tick

    def get_last_action(self):
        return self.keys

    def get_last_reward(self):
        return self.reward if self.tick == self.end else 0

    def is_episode_finished(self):
        return self.tick == self.end

    def is_player_dead(self):
        return False

    def is_episode_timeout_reached(self):
        return False


def adapter(game):
    engine = Engine.__new__(Engine)
    engine._game = game
    engine._names = ("MOVE_FORWARD", "USE")
    engine._pending_seed = None
    return engine


class Correction:
    def __init__(self, plan):
        self.plan = plan
        self.calls = []

    def choose(self, trail, at):
        self.calls.append((len(trail), at))
        return (0, self.plan) if at == 16 else None


class ArenaTests(unittest.TestCase):
    def test_sparse_pre_action_samples_and_complete_cut(self):
        g = Game()
        row = trial(adapter(g), 47, (GO,)*640, True, None)
        self.assertEqual(g.frames, list(range(0, 545*4, 64)))
        self.assertEqual([p[0] for p in row.trail], [t % 255 for t in g.frames])
        self.assertEqual(len(row.prefixes), 35)
        self.assertEqual((row.seed, row.status, row.steps, row.choice, row.by544),
                         (47, "cut", 640, -1, False))
        self.assertEqual(row, trial(adapter(Game()), 47, (GO,)*640, True, None))

    def test_one_commit_at_a_matching_checkpoint(self):
        plan = (GO,)*38
        fixed = trial(adapter(Game()), 23, plan, True, None)
        correction = Correction((GO,)*16 + (USE,)*22)
        changed = trial(adapter(Game()), 23, plan, True, correction)
        self.assertEqual(correction.calls, [(1, 0), (2, 16)])
        self.assertEqual(changed.choice, 0)
        self.assertEqual(changed.prefixes[:2], fixed.prefixes[:2])
        self.assertNotEqual(changed.prefixes[2], fixed.prefixes[2])
        self.assertNotEqual(changed.digest, fixed.digest)
        with self.assertRaisesRegex(ValueError, "Correction"):
            trial(adapter(Game()), 23, plan, True, Correction((USE,)*38))

    def test_raw_sensor_and_clock_mismatches_survive_pooling(self):
        reference = trial(adapter(Game()), 42, (GO,), True, None)
        for change in ("sound", "clock"):
            game = Game()
            if change == "sound":
                game.audio_buffer[[0, -1], :] = 1
            else:
                game.get_episode_time = lambda: 1
            other = trial(adapter(game), 42, (GO,), True, None)
            self.assertEqual(reference.trail, other.trail)
            self.assertNotEqual(reference.prefixes, other.prefixes)

    def test_terminal_interrupts_and_exact_horizon(self):
        for end, by544 in ((3, True), (544*4, True), (544*4+1, False)):
            game = Game(end)
            result = trial(adapter(game), 5, (GO,)*640, False, None)
            self.assertEqual(game.tick, end)
            self.assertEqual(result.trail, [])
            self.assertEqual((result.status, result.steps, result.by544),
                             ("exit", (end+3)//4, by544))

    def test_invalid_controls_terminal_or_deadline_stop(self):
        game = Game()
        game.get_last_action = lambda: [0, 1]
        with self.assertRaisesRegex(RuntimeError, "buttons"):
            trial(adapter(game), 5, (GO,), False, None)
        with self.assertRaisesRegex(RuntimeError, "Ambiguous"):
            trial(adapter(Game(1, 0)), 5, (GO,), False, None)
        with self.assertRaises(ValueError):
            trial(adapter(Game()), 5, (("UNKNOWN",),), False, None)
        with self.assertRaises(TimeoutError):
            trial(adapter(Game()), 5, (GO,), True, None, deadline=0)

    def test_frozen_policy_transferred_once_and_jobs_ordered(self):
        context = MagicMock()
        pool = context.Pool.return_value
        pool.map_async.return_value.get.return_value = ["adaptive", "fixed", "adaptive"]
        with patch("binary.doom.arena144.mp.get_context", return_value=context):
            with Arena("unused", 2, None) as arena:
                policy = Correction((GO,))
                jobs = [(n, (GO,), True, p) for n, p in [(9, policy), (1, None), (7, policy)]]
                for _ in range(2):
                    self.assertEqual(arena.play(jobs), ["adaptive", "fixed", "adaptive"])
                self.assertEqual(arena.games, 6)
                self.assertEqual(context.Pool.call_count, 1)
                self.assertEqual(context.Pool.call_args.args[2][2], [policy])
                self.assertEqual(pool.map_async.call_args.args[1],
                                 [(9, (GO,), True, 0), (1, (GO,), True, None), (7, (GO,), True, 0)])
                policy.plan = (USE,)
                arena.play(jobs)
                self.assertEqual(context.Pool.call_count, 2)
        self.assertEqual(pool.join.call_count, 2)


if __name__ == "__main__":
    unittest.main()
