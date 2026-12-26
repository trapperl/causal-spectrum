"""Self-play selection checks with a synthetic game. No game files."""

from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from . import selfplay, selfplay_final
from .engine import TICS


class FakePool:
    """Firing first always wins. Seeds are recorded to detect reuse."""

    def __init__(self):
        self.games, self.calls = 0, []

    def play(self, jobs):
        self.games += len(jobs)
        self.calls.append({seed for _, seed, _ in jobs})
        return [(i, seed, "exit" if "ATTACK" in plan[0] or seed % 5 == 0 else "cut", len(plan))
                for i, seed, plan in reversed(jobs)]


class SelfPlayTests(unittest.TestCase):
    def test_edits_never_change_the_parent_and_stay_playable(self):
        parent = tuple([("MOVE_FORWARD",), (), ("ATTACK", "TURN_LEFT")]*40)
        copy, rng = tuple(parent), Random(3)
        kinds = set()
        for _ in range(600):
            child, note = selfplay.mutate(parent, rng, [parent[:-5]])
            kinds.update(note.split("+"))
            self.assertLessEqual(len(child), 700)
            for move in child:
                self.assertEqual(move, tuple(sorted(set(move))))
                self.assertFalse({"TURN_LEFT", "TURN_RIGHT"} <= set(move))
                self.assertFalse({"MOVE_LEFT", "MOVE_RIGHT"} <= set(move))
        self.assertEqual(parent, copy)
        self.assertEqual(len(kinds), 11)

    def test_every_stage_uses_new_starts_and_a_real_gain_is_found(self):
        pool = FakePool()
        plan = [("MOVE_FORWARD",)]*60
        with (TemporaryDirectory() as folder, patch.object(selfplay, "EXTRA", 40),
              patch.object(selfplay, "STAGES", ((60, 5), (10, 5))),
              patch.object(selfplay.time, "monotonic", side_effect=[0, 0] + [1]*2 + [99]*9),
              redirect_stdout(StringIO())):
            best, history = selfplay.improve(pool, plan, Path(folder), 2)
            self.assertEqual(json.loads((Path(folder)/"best.json").read_text()),
                             [list(a) for a in best])
        used = set()
        for seeds in pool.calls:
            self.assertTrue(used.isdisjoint(seeds))
            used |= seeds
        self.assertTrue(used.isdisjoint(range(14900000, 14900020)))
        self.assertIn("ATTACK", best[0])
        self.assertTrue(any(r["accepted"] for r in history))

    def test_equal_plans_do_not_replace_the_best(self):
        class Same(FakePool):
            def play(self, jobs):
                return [(i, s, "cut", 1) for i, s, _ in jobs]
        plan = [("MOVE_FORWARD",)]*60
        with (TemporaryDirectory() as folder, patch.object(selfplay, "STAGES", ((8, 2),)),
              patch.object(selfplay.time, "monotonic", side_effect=[0, 0, 1, 99]),
              redirect_stdout(StringIO())):
            best, _ = selfplay.improve(Same(), plan, Path(folder), 2)
        self.assertEqual(best, tuple(plan))
        self.assertEqual(TICS, 4)

    def test_final_counts_are_paired_by_start(self):
        rows = [("control", 1, "exit", 5), ("control", 2, "cut", 5), ("control", 3, "exit", 5),
                ("champion", 3, "exit", 4), ("champion", 2, "exit", 4), ("champion", 1, "death", 2)]
        self.assertEqual(selfplay_final.compare(rows, "control", "champion"),
                         dict(games=3, control=2, arm=2, gained=1, lost=1, both=1))
        with self.assertRaises(ValueError):
            selfplay_final.compare(rows[:-1], "control", "champion")


if __name__ == "__main__":
    unittest.main()
