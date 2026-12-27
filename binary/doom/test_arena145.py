"""Non-game checks of the harder Hangar runner and its replay boundaries."""

import unittest
from unittest.mock import MagicMock, patch

from . import arena145 as arena
from .test_arena144 import Game, adapter, GO, USE


PLAN = (GO,)*538 + ((),)*96


class Policy:
    def __init__(self, changes):
        self.changes = changes
        self.calls = []

    def choose(self, trail, at, choices):
        self.calls.append((at, len(trail), choices))
        return self.changes.get(at)


class ArenaTests(unittest.TestCase):
    def test_multiple_decisions_use_only_previous_choices_and_replay(self):
        changes = {16: (1, (USE,)*16), 32: (2, ((),)*4), 528: (3, (USE,)*10),
                   538: (4, (GO,)*2), 618: (5, (USE,)*16)}
        policy = Policy(changes)
        game = Game()
        row = arena.trial(adapter(game), 3, PLAN, True, policy)
        offsets = list(range(0, 538, 16)) + [538, 554, 570, 586, 602, 618]
        self.assertEqual(game.frames, [i*4 for i in offsets])
        self.assertEqual((row.steps, row.status), (634, "cut"))
        self.assertEqual(row.choices, tuple((k, v[0]) for k, v in changes.items()))
        self.assertEqual(policy.calls, [(at, i+1, tuple(c for c in row.choices if c[0] < at))
                                        for i, at in enumerate(offsets)])
        replay = list(PLAN)
        for at, (_, moves) in changes.items():
            replay[at:at+len(moves)] = moves
        fixed = arena.trial(adapter(Game()), 3, replay, True, None)
        self.assertEqual(fixed.choices, ())
        self.assertEqual(fixed.prefixes, row.prefixes)
        self.assertEqual(fixed.digest, row.digest)
        self.assertEqual(row, arena.trial(adapter(Game()), 3, PLAN, True, Policy(changes)))
        base = arena.trial(adapter(Game()), 3, PLAN, True, None)
        self.assertEqual(base.prefixes[:2], row.prefixes[:2])
        self.assertNotEqual(base.prefixes[2], row.prefixes[2])
        self.assertEqual(PLAN[16], GO)

    def test_forbid_overlap_empty_overflow_and_no_sensors(self):
        for changes in ({16: (1, (USE,)*17), 32: (2, (GO,))}, {0: (0, (USE,))},
                        {0: (1, ())}, {618: (3, (GO,)*17)}, {0: (1, (("UNKNOWN",),))}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                arena.trial(adapter(Game()), 5, PLAN, True, Policy(changes))
        with self.assertRaises(ValueError):
            arena.trial(adapter(Game()), 7, PLAN, False, Policy({}))
        with self.assertRaises(ValueError):
            arena.trial(adapter(Game()), 7, PLAN[:-1], False, None)
        with self.assertRaises(TimeoutError):
            arena.trial(adapter(Game()), 7, PLAN, False, None, deadline=0)

    def test_terminal_boundaries_and_actual_buttons_each_tic(self):
        for end in (1, 538*4, 538*4+1, 634*4):
            game = Game(end)
            result = arena.trial(adapter(game), 9, PLAN, False, None)
            self.assertEqual((result.status, result.by538, game.tick), ("exit", end <= 538*4, end))
        game = Game()
        game.get_last_action = lambda: [0, 1] if game.tick == 3 else game.keys
        with self.assertRaisesRegex(RuntimeError, "buttons"):
            arena.trial(adapter(game), 9, PLAN, False, None)
        with self.assertRaisesRegex(RuntimeError, "Ambiguous"):
            arena.trial(adapter(Game(2, 0)), 1, PLAN, False, None)

    def test_harder_skill_and_worker_handoff(self):
        fake = adapter(Game(end=3))
        with (patch.object(arena, "Engine") as engine, patch.object(arena, "Finalize"),
              patch.object(arena, "_ENGINE", None, create=True),
              patch.object(arena, "_IWAD", "unused", create=True),
              patch.object(arena, "_DEADLINE", None, create=True),
              patch.object(arena, "_POLICIES", [], create=True)):
            engine.return_value.__enter__.return_value = fake
            result = arena._run((17, PLAN, True, None))
            engine.assert_called_once_with("unused", skill=2)
            self.assertTrue(result.by538)
        context = MagicMock()
        pool = context.Pool.return_value
        pool.map_async.return_value.get.return_value = ["changed", "control", "another"]
        policy = Policy({})
        with (patch.object(arena.mp, "get_context", return_value=context),
              arena.Arena("unused", 2, None) as jobs):
            batch = [(n, PLAN, True, p) for n, p in [(9, policy), (8, None), (7, policy)]]
            for _ in range(2):
                self.assertEqual(jobs.play(batch), ["changed", "control", "another"])
            self.assertEqual(jobs.games, 6)
            self.assertEqual(context.Pool.call_count, 1)
            self.assertEqual(context.Pool.call_args.args[2][2], [policy])
            self.assertEqual([r[3] for r in pool.map_async.call_args.args[1]], [0, None, 0])


if __name__ == "__main__":
    unittest.main()
