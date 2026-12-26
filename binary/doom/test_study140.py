"""Synthetic rehearsal only. No original game or owner data needed."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import demo140, experiment, stream, study140
from .model import GO, LEFT, RIGHT, USE
from .test_experiment import FakeEngine
from .test_model import observation


class TurnFixture(FakeEngine):
    """A turn changes the picture. Success requires facing the initial direction."""

    version = study140.VERSION

    def reset(self, seed):
        self.resets.append(seed)
        self.seed, self.tic, self.tick = seed, 0, 0
        self.yaw = self.forward = 0
        return observation(25)

    def step(self, buttons):
        self.tick += 1
        self.tic += 4
        self.yaw += int(buttons == RIGHT) - int(buttons == LEFT)
        self.forward += int(not self.yaw and buttons == GO)
        if not self.yaw and self.forward and buttons == USE:
            return None, buttons, "exit"
        if self.tick >= 10:
            return None, buttons, "timeout"
        return observation(200 if self.yaw else 110 if self.forward else 25), buttons, "playing"


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.folder / "private.av.gz"
        self.out = self.folder / "study"
        self.engine = TurnFixture()
        info = dict(map="E1M1", mode="human", skill=1, seed=7,
                    wad_sha256=self.engine.wad_sha256, version=study140.VERSION)
        with stream.recording(self.source, info) as write:
            write(0, observation(25), GO, "playing")
            write(4, observation(110), USE, "exit")

    def test_paired_scoring_with_calibration_and_perturbations(self):
        real_run = experiment.run

        def small_run(engine, args, deadline):
            # Use 12 synthetic practice decisions. Keep all policy/seed pairs.
            args.steps, args.block, args.seed = 12, 12, 100
            return real_run(FakeEngine(), args, deadline)

        before = stream.digest(self.source)
        with (patch.object(demo140, "DECISIONS", 2),
              patch.object(experiment, "run", small_run),
              patch.object(study140.shutil, "disk_usage", return_value=SimpleNamespace(free=2**34)),
              redirect_stdout(StringIO())):
            result = study140.study(self.engine, self.out, self.source, None)
        self.assertEqual(before, stream.digest(self.source))
        self.assertTrue(result["complete"])
        self.assertEqual(result, stream.load(self.out / "summary.json"))
        self.assertNotIn(str(self.folder), stream.encode(result))
        self.assertEqual(result["calibration"]["identical_rgb"], 2)
        baseline = stream.load(self.out / "baseline" / "model.json")
        fitted = stream.load(self.out / "model.json")
        self.assertEqual(baseline["sources"], fitted["sources"])
        self.assertEqual(baseline["model"]["tree"], fitted["model"]["tree"])
        self.assertNotIn("route", baseline["model"])
        self.assertEqual(len(fitted["model"]["route"]["moves"]), 2)
        self.assertEqual(len(result["trials"]), 18)
        for group, seed, prefix in study140.TRIALS:
            rows = {r["arm"]: r for r in result["trials"]
                    if r["group"] == group and r["seed"] == seed}
            self.assertEqual(set(rows), {"139", "140", "playback"})
            for row in rows.values():
                self.assertEqual(row["audited"], row["steps"])
                self.assertEqual(row["forced"], len(prefix))
            self.assertEqual(rows["140"]["status"], "exit")
            self.assertEqual(rows["140"]["events"]["hit_exit"], 1)
            self.assertEqual(rows["playback"]["changed_actions"], 0)
            if prefix:
                self.assertEqual(rows["playback"]["status"], "timeout")
                self.assertEqual(rows["140"]["events"]["completed_recoveries"], 1)
                self.assertGreater(rows["140"]["changed_actions"], 0)
            else:
                self.assertEqual(rows["140"]["changed_actions"], 0)

    def test_no_overwrite_or_reserved_seed(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            study140.study(self.engine, self.out, self.source, None)
        self.assertFalse(self.engine.resets)
        for _, seed, _ in study140.TRIALS:
            self.assertNotIn(seed, range(14900000, 14900020))


if __name__ == "__main__":
    unittest.main()
