"""Synthetic counterfactual checks. These games do not count as Hangar exits."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import demo140, experiment, practice141, record, stream, study141
from .engine import VERSION
from .experience import Experience
from .model import GO, USE
from .navigation import Route
from .test_experiment import FakeEngine
from .test_model import observation


class BranchGame:
    """Normal practice differs from the demo. One pause prevents a delayed crash."""

    wad_sha256 = FakeEngine.wad_sha256
    version = VERSION
    length = 20

    def __init__(self, path=None, skill=1, initial_seed=None):
        self.calibration = initial_seed is not None
        self.seeds = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def reset(self, seed):
        self.seeds.append(seed)
        self.i, self.tic, self.wrong = 0, 0, False
        return self.view()

    def view(self):
        if self.wrong and self.i >= 9:
            return observation(245)
        return observation(10 + self.i * 8 + (0 if self.calibration else 2))

    def step(self, move):
        if self.i == 5:
            self.wrong = ("MOVE_FORWARD" in move) != self.calibration
        self.i += 1
        self.tic += 4
        if self.i == self.length:
            return None, move, "exit" if not self.wrong and move == USE else "death"
        return self.view(), move, "playing"


class PracticeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "demo.av.gz"
        self.out = self.root / "run"
        info = dict(map="E1M1", version=VERSION, mode="human", seed=31, skill=1,
                    wad_sha256=BranchGame.wad_sha256)
        game = BranchGame(initial_seed=31)
        obs = game.reset(31)
        with stream.recording(self.source, info) as append:
            for i in range(game.length):
                move = USE if i == game.length-1 else GO
                now, tic = obs, game.tic
                obs, actual, status = game.step(move)
                append(tic, now, actual, status)
        self.route = Route.fit(self.source)

    def test_actual_intervention_matches_history_and_changes_outcome(self):
        game = BranchGame()
        model = SimpleNamespace(route=self.route, lessons=Experience())
        stats = practice141.compare(game, model, 5, None)
        self.assertEqual(stats["at"], 5)
        self.assertEqual(stats["control"], "death")
        self.assertGreater(stats["variant_exits"], 0)
        self.assertEqual(stats["mismatched_prefixes"], 0)
        self.assertEqual(stats["pairs"]+1, len(game.seeds))
        self.assertEqual(set(game.seeds), {5})
        self.assertEqual(set(model.lessons.pairs), {5})
        control = practice141.follow(game, 5, self.route, None)
        plan, benefit, _ = model.lessons.intervention(5, control.samples[5])
        self.assertEqual(plan[0], ())
        self.assertGreater(benefit, 0)
        with self.assertRaises(TimeoutError):
            practice141.follow(game, 5, self.route, 0)

    def test_reject_mismatched_audio_even_if_fork_frame_matches(self):
        class Unpaired(BranchGame):
            def view(self):
                rgb, pcm = super().view()
                if len(self.seeds) > 1 and self.i == 2:
                    pcm[0, 0] = 1
                return rgb, pcm
        model = SimpleNamespace(route=self.route, lessons=Experience())
        stats = practice141.compare(Unpaired(), model, 5, None)
        self.assertGreater(stats["mismatched_prefixes"], 0)
        self.assertEqual(stats["pairs"], 0)
        self.assertFalse(model.lessons.pairs)

    def test_death_always_loses_to_survival_even_with_better_views(self):
        survived = practice141.Attempt([47]*100, [b"a"], [], "cut")
        death = practice141.Attempt([0]*98, [b"a"], [], "death")
        self.assertLess(practice141.gain(survived, death, 0), 0)
        self.assertGreater(practice141.gain(death, survived, 0), 0)

    def test_only_the_observed_direction_gets_survival_credit(self):
        lessons, danger = Experience(), (1, 0, 1)
        right = ("MOVE_RIGHT",)
        lessons.finish([(danger, GO, None)] * 6, "death")
        lessons.finish([(danger, right, None)] * 6, "exit")
        self.assertEqual(lessons.safer(danger, GO)[0], right)

    def test_practice_and_test_seeds_disjoint(self):
        train = [s for pair in study141.PRACTICE for s in pair]
        tests = [s for _, s, _ in study141.TRIALS]
        self.assertTrue(set(train).isdisjoint(tests))
        self.assertEqual(len(set(train)), len(train))
        self.assertTrue(set(train+tests).isdisjoint(range(14900000, 14900020)))
        self.assertEqual(len({s for g, s, _ in study141.TRIALS if g == "fresh"}), 16)

    def test_end_to_end_held_out_agent_audit_and_no_crossover(self):
        real_run = experiment.run

        def small_run(engine, args, deadline):
            args.steps, args.block, args.seed = 12, 12, 100
            return real_run(FakeEngine(), args, deadline)

        before = stream.digest(self.source)
        with (patch.object(study141, "Engine", BranchGame),
              patch.object(record, "identify", return_value=("Synthetic", BranchGame.wad_sha256)),
              patch.object(demo140, "DECISIONS", BranchGame.length),
              patch.object(experiment, "run", small_run),
              patch.object(study141, "PRACTICE", ((101, 201), (102, 202))),
              patch.object(study141, "TRIALS", (("fresh", 301, ()),)),
              patch("shutil.disk_usage", return_value=SimpleNamespace(free=2**34)),
              redirect_stdout(StringIO())):
            report = study141.study(None, self.out, self.source, None)
            with self.assertRaises(FileExistsError):
                study141.study(None, self.out, self.source, None)
        self.assertEqual(stream.digest(self.source), before)
        self.assertEqual(stream.load(self.out / "summary.json"), report)
        self.assertTrue(report["complete"])
        for check in report["calibration"].values():
            self.assertEqual(check["status"], "exit")
            self.assertEqual(check["identical_rgb"], BranchGame.length)
        self.assertEqual(report["experience"]["episodes"], 2)
        self.assertEqual(report["exits"]["fresh"], {"141": 1})
        self.assertEqual([row["status"] for row in report["trials"]], ["exit", "death", "death"])
        self.assertEqual(report["trials"][0]["first_change"], 6)
        self.assertEqual(report["trials"][0]["policy"]["intervention"], 1)
        self.assertNotIn(str(self.root), stream.encode(report))
        for row in report["trials"]:
            self.assertEqual(row["audited"], row["steps"])
        player = experiment.load_checkpoint(self.out / "model.json", BranchGame.wad_sha256)
        self.assertEqual(player.lessons.episodes, 2)
        base = experiment.load_checkpoint(self.out / "control/model.json", BranchGame.wad_sha256)
        self.assertIsNone(base.lessons)
        self.assertEqual(base.route.to_dict(), player.route.to_dict())


if __name__ == "__main__":
    unittest.main()
