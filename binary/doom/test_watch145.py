"""Parity between the live viewer and the sparse runner, using synthetic data."""

from contextlib import nullcontext, redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from . import watch145
from .arena145 import OFFSETS, trial
from .landmarks144 import context
from .places145 import Places
from .planner145 import Planner, fit_banks
from .test_arena144 import Game, GO, USE, adapter
from .test_arena145 import PLAN


class WatchTests(unittest.TestCase):
    def test_keep_then_two_corrections_match_the_scored_path(self):
        trail = trial(adapter(Game()), 3, PLAN, True, None).trail

        def rows(at, take):
            history = context(trail[:OFFSETS.index(at)+1])
            return [(history, action, (0,)*42 + (255*int(action == take),))
                    for action in (0, 1)]*3

        agent = Planner(PLAN, Places.fit([trail]), {16: (USE,), 32: (USE,), 538: (USE,)},
                        fit_banks({16: rows(16, False), 32: rows(32, True)}),
                        fit_banks({538: rows(538, True)}))
        expected = trial(adapter(Game(538*4+1)), 3, PLAN, True, agent)
        live = adapter(Game(538*4+1))
        live._human, live._stride, live.wad_sha256 = False, 1, "test"
        data = dict(wad_sha256="test", model=agent.to_dict())
        with (patch.object(watch145, "Engine", return_value=nullcontext(live)) as engine,
              patch.object(watch145.stream, "load", return_value=data),
              redirect_stdout(StringIO()) as log):
            result = watch145.main(["--seed", "3", "--commentary"])
            self.assertEqual(engine.call_args.kwargs["skill"], 2)
            data["wad_sha256"] = "other"
            with self.assertRaisesRegex(ValueError, "IWAD"):
                watch145.main([])
        self.assertEqual(result["choices"], expected.choices)
        self.assertEqual(expected.choices, ((32, 33), (538, 539)))
        self.assertEqual(live._game.keys, [False, True])
        self.assertEqual((result["steps"], result["status"]), (expected.steps, expected.status))
        self.assertTrue(result["by634"] and not result["by538"])
        for phrase in ("estimated region", "graph hops", "Exit forecasts", "Keep current controls",
                       "Apply correction"):
            self.assertIn(phrase, log.getvalue())


if __name__ == "__main__":
    unittest.main()
