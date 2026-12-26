"""End-to-end study on a synthetic delayed consequence. No game files."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import demo140, experiment, record, stream, study141, study142, study143
from .engine import VERSION
from .model import GO, USE, LEFT
from .test_experiment import FakeEngine
from .test_study141 import BranchGame


class Study143Tests(unittest.TestCase):
    def test_disjoint_roles(self):
        train = [s for pair in study141.PRACTICE for s in pair] + list(study142.ADAPT)
        fresh = [s for g, s, _ in study143.TRIALS if g == "fresh"]
        self.assertEqual(len(set(fresh)), 24)
        pairs = set(study143.PAIR_SEEDS)
        self.assertEqual(len(pairs), 24)
        self.assertTrue(pairs.isdisjoint(train))
        self.assertTrue(pairs.isdisjoint(s for _, s, _ in study143.TRIALS))
        self.assertTrue(set(fresh).isdisjoint(train))
        self.assertTrue(set(fresh).isdisjoint(s for _, s, _ in study142.TRIALS))
        self.assertTrue(pairs.isdisjoint(range(14900000, 14900020)))
        self.assertTrue(set(fresh).isdisjoint({s for _, s, _ in study141.TRIALS}))
        self.assertTrue(set(fresh+train).isdisjoint(range(14900000, 14900020)))

    def test_one_changed_action_wins_and_the_test_cannot_teach(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        demo, root = folder / "demo.av.gz", folder / "session"
        info = dict(map="E1M1", version=VERSION, mode="human", seed=31, skill=1,
                    wad_sha256=BranchGame.wad_sha256)
        game = BranchGame(initial_seed=31)
        obs = game.reset(31)
        with stream.recording(demo, info) as append:
            for i in range(game.length):
                now, tic = obs, game.tic
                obs, move, status = game.step(USE if i == game.length-1 else GO)
                append(tic, now, move, status)
        original = stream.digest(demo)
        run = experiment.run

        def small_run(engine, args, deadline):
            args.steps, args.block, args.seed = 12, 12, 100
            return run(FakeEngine(), args, deadline)

        with (patch.object(study141, "Engine", BranchGame),
              patch.object(study143, "Engine", BranchGame),
              patch.object(record, "identify", return_value=("Synthetic", BranchGame.wad_sha256)),
              patch.object(demo140, "DECISIONS", BranchGame.length),
              patch.object(experiment, "run", small_run),
              patch.object(study141, "PRACTICE", ((101, 201), (102, 202))),
              patch.object(study142, "ADAPT", (303,)),
              patch.object(study143, "PAIR_SEEDS", tuple(range(501, 507))),
              patch.object(study143, "TRIALS", (("fresh", 401, ()), ("turned", 402, (LEFT,)))),
              patch("shutil.disk_usage", return_value=SimpleNamespace(free=2**35)),
              redirect_stdout(StringIO())):
            report = study143.study(None, root, demo, None)
            with self.assertRaises(FileExistsError):
                study143.study(None, root, demo, None)
        self.assertTrue(report["complete"])
        self.assertEqual(stream.load(root / "summary.json"), report)
        self.assertEqual(stream.digest(demo), original)
        self.assertEqual(len(report["trials"]), 6)
        self.assertEqual(report["calibration"]["143"]["identical_rgb"], BranchGame.length)
        self.assertEqual(report["training"]["pairs"], 6)
        self.assertTrue(all(p["matched"] and p["baseline"] == "death" and p["variant"] == "exit"
                            for p in report["pairs"]))
        self.assertEqual(report["paired_results"]["fresh"], {"gained": 1, "unchanged_exits": 0})
        self.assertTrue(all(t["audited"] == t["steps"] for t in report["trials"]))
        self.assertEqual([r["status"] for r in report["trials"][:3]], ["exit", "exit", "death"])
        played = report["trials"][0]
        self.assertEqual(played["changed_actions"], 1)
        self.assertEqual(played["first_change"], 6)
        self.assertEqual(played["map"]["changed_by_map"], 0)
        data = stream.load(root / "map.json")
        self.assertEqual(data["seed"], 401)
        self.assertEqual(len(data["points"]), game.length)
        self.assertTrue({"kind", "possible", "changed", "confident"} <= set(data["fields"]))
        self.assertTrue(set(data["fields"]).isdisjoint({"action", "actual", "sound", "rgb"}))
        self.assertNotIn(str(folder), stream.encode(data))
        pages = list((root/"tests").glob("*.html"))
        self.assertEqual(len(pages), 2)
        self.assertTrue(all(">Revisits<" in path.read_text() for path in pages))
        player = experiment.load_checkpoint(root / "model.json", BranchGame.wad_sha256)
        self.assertTrue(all(p.seed not in {31, 401, 402} for p in player.atlas.paths))
        old = experiment.load_checkpoint(root / "baseline/model.json", BranchGame.wad_sha256)
        study143.frozen(root, player, old, report)

        class DifferentSound(BranchGame):
            def view(self):
                rgb, pcm = super().view()
                if len(self.seeds) == 2 and self.i == 3:
                    pcm[0] = 1
                return rgb, pcm

        pair = player.guide.calibrate(DifferentSound(), player, 701, None)
        self.assertEqual(pair["variant"], "exit")
        self.assertFalse(pair["matched"])
        self.assertEqual(len(player.guide.gate), 6)
        player.guide.limits[0] += 1
        with self.assertRaises(RuntimeError):
            study143.frozen(root, player, old, report)


if __name__ == "__main__":
    unittest.main()
