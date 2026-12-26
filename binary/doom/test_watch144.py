"""Check the unscored viewer against the sparse evaluation runner."""

from contextlib import nullcontext, redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from . import watch144
from .arena144 import CHAMPION, trial
from .landmarks144 import RouteMap
from .reflex144 import Change, Reflex, features, pad
from .test_arena144 import Game, GO, USE, adapter


class WatchTests(unittest.TestCase):
    def test_live_and_scored_paths_choose_the_same_correction(self):
        prefix = trial(adapter(Game()), 1, (GO,)*32, True, None).trail
        chart = RouteMap.fit([(prefix, True)])
        cases = [(*features(chart, prefix), 3)]
        change = Change(16, pad((GO,)*16 + (USE,)*530), cases)
        agent = Reflex((GO,)*CHAMPION, chart, [change], threshold=0, support=1)
        expected = trial(adapter(Game(544*4+1)), 3, pad(agent.champion), True, agent)
        live = adapter(Game(544*4+1))
        live._human, live._stride, live.wad_sha256 = False, 1, "test"
        data = dict(wad_sha256="test", model=agent.to_dict())
        with (patch.object(watch144, "Engine", return_value=nullcontext(live)),
              patch.object(watch144.stream, "load", return_value=data),
              redirect_stdout(StringIO()) as log):
            result = watch144.main(["--seed", "3", "--commentary"])
            data["wad_sha256"] = "other"
            with self.assertRaisesRegex(ValueError, "IWAD"):
                watch144.main([])
        self.assertEqual(result["correction_decision"], expected.choice+1)
        self.assertEqual((expected.choice, live._game.keys), (16, [False, True]))
        self.assertEqual((result["steps"], result["status"]), (expected.steps, expected.status))
        self.assertTrue(result["by640"] and not result["by544"])
        self.assertIn("estimated landmark", log.getvalue())


if __name__ == "__main__":
    unittest.main()
