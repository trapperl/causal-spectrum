"""Rehearse collection through replay with synthetic observations and outcomes."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from binary.doom import experiment, stream


class FakeEngine:
    """Exercise the engine boundary. Its scripted terminal flags do not score play."""

    wad_sha256 = "f" * 64
    version = "synthetic"

    def __init__(self, interrupt=None):
        self.interrupt = interrupt
        self.resets = []

    def reset(self, seed):
        self.resets.append(seed)
        self.seed = seed
        self.tick = 0
        self.tic = 7
        return self.observation(())

    def observation(self, buttons):
        # The following frame can depend on a control, never the preceding frame.
        level = (self.seed + 53 * self.tick + 17 * len(buttons)) % 256
        image = np.full((240, 320, 3), level, dtype=np.uint8)
        pcm = np.empty((2520, 2), dtype=np.int16)
        pcm[:] = (100 + self.tick, -2000 if self.tick % 3 else 0)
        return image, pcm

    def step(self, buttons):
        self.tick += 1
        self.tic += 4
        if self.interrupt == (self.seed, self.tick):
            raise TimeoutError("Synthetic interruption")
        # Preflight always has room for the complete clock and sensor check.
        if self.seed != 100 and self.tick == 12:
            return None, buttons, "exit" if self.seed % 2 else "death"
        return self.observation(buttons), buttons, "playing"


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def pilot(self, engine, name="pilot", **changes):
        args = dict(out=self.folder / name, demos=None, resume=False, vision="grid",
                    mute=False, fast=False, skill=1, seed=100, steps=24, block=12,
                    episodes=2, test_steps=14, merge=True)
        args.update(changes)
        with redirect_stdout(StringIO()):
            return experiment.run(engine, SimpleNamespace(**args), deadline=None)

    def test_full_pilot_roles_controls_and_replay(self):
        summary = self.pilot(FakeEngine())
        folder = self.folder / "pilot"
        self.assertTrue(summary["complete"])
        self.assertTrue(summary["smoke"]["identical"])
        self.assertEqual(summary, stream.load(folder / "summary.json"))
        self.assertEqual(summary["validation"]["seed"], 100100)
        self.assertGreater(summary["forecast"]["rows"], 0)
        self.assertEqual([s["mode"] for s in summary["train"]], ["probe", "practice"])
        self.assertEqual(summary["training"]["decisions"], 24)
        self.assertEqual(summary["training"]["exits"], 1)
        checkpoint = folder / "model.json"
        self.assertEqual(summary["model_sha256"], stream.digest(checkpoint))
        self.assertEqual(stream.load(checkpoint)["sources"],
                         [s["recording_sha256"] for s in summary["train"]])
        self.assertEqual(len(summary["tests"]), 8)
        for seed in (200100, 200101):
            same_start = [s for s in summary["tests"] if s["seed"] == seed]
            self.assertEqual({s["arm"] for s in same_start}, {"model", "probe", "imitate", "muted"})
            for s in same_start:
                self.assertEqual(s["replayed"], s["steps"])
                self.assertEqual(s["status"], "exit" if seed % 2 else "death")
                path = folder / "test" / s["arm"] / f"{s['mode']}-{seed}.av.gz"
                self.assertEqual(stream.header(path)["options"]["audio"], s["arm"] != "muted")
                self.assertEqual(stream.digest(path), s["recording_sha256"])
        model = experiment.load_checkpoint(checkpoint, FakeEngine.wad_sha256)
        with self.assertRaises(ValueError):
            experiment.load_checkpoint(checkpoint, "0" * 64)
        path = next((folder / "test" / "model").glob("*.av.gz"))
        trace = path.with_suffix(".jsonl")
        trace.write_text("{}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            experiment.audit(path, model)

    def test_interrupt_training_then_evaluation_and_resume(self):
        uninterrupted = self.pilot(FakeEngine(), "baseline", episodes=1)
        folder = self.folder / "pilot"
        with self.assertRaises(TimeoutError):
            self.pilot(FakeEngine((102, 5)), episodes=1)
        partial = stream.load(folder / "summary.json")
        self.assertFalse(partial["complete"])
        self.assertEqual(len(partial["train"]), 1)
        self.assertFalse((folder / "train" / "practice-102.av.gz").exists())
        with self.assertRaises(ValueError):
            self.pilot(FakeEngine(), episodes=1, resume=True, skill=2)
        second = FakeEngine((200100, 4))
        with self.assertRaises(TimeoutError):
            self.pilot(second, episodes=1, resume=True)
        self.assertEqual(second.resets, [102, 200100])
        final = FakeEngine()
        resumed = self.pilot(final, episodes=1, resume=True)
        self.assertEqual(final.resets, [200100] * 4)
        self.assertEqual(resumed["model_sha256"], uninterrupted["model_sha256"])
        self.assertEqual(resumed["forecast"], uninterrupted["forecast"])
        for group in ("train", "tests"):
            for field in ("action_digest", "recording_sha256", "status"):
                self.assertEqual([s[field] for s in resumed[group]],
                                 [s[field] for s in uninterrupted[group]])
        done = FakeEngine()
        self.assertEqual(self.pilot(done, episodes=1, resume=True), resumed)
        self.assertEqual(done.resets, [])
        (folder / "model.json").write_text("{}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.pilot(FakeEngine(), episodes=1, resume=True)

    def test_mute_only_and_short_decision_caps(self):
        summary = self.pilot(FakeEngine(), mute=True, fast=True, merge=False,
                             vision="flat", steps=15, episodes=1, test_steps=10)
        self.assertEqual([s["steps"] for s in summary["train"]], [12, 3])
        self.assertEqual(summary["train"][-1]["status"], "cut")
        self.assertEqual({s["arm"] for s in summary["tests"]}, {"model", "probe", "imitate"})
        self.assertTrue(all(s["status"] == "cut" for s in summary["tests"]))

    def test_preflight_rejects_silent_audio(self):
        class Silent(FakeEngine):
            def observation(self, buttons):
                frame, pcm = super().observation(buttons)
                pcm.fill(0)
                return frame, pcm
        with self.assertRaises(RuntimeError):
            self.pilot(Silent())
        self.assertFalse((self.folder / "pilot" / "model.json").exists())


if __name__ == "__main__":
    unittest.main()
