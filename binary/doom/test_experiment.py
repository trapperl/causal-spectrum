"""Rehearse collection through replay with synthetic observations and outcomes."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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
                self.assertNotIn("prefix", stream.header(path))
                self.assertEqual(stream.digest(path), s["recording_sha256"])
        model = experiment.load_checkpoint(checkpoint, FakeEngine.wad_sha256)
        with self.assertRaises(ValueError):
            experiment.load_checkpoint(checkpoint, "0" * 64)
        path = next((folder / "test" / "model").glob("*.av.gz"))
        trace = path.with_suffix(".jsonl")
        trace.write_text("{}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            experiment.audit(path, model)

    def test_forced_start_observes_actual_controls_without_choosing(self):
        events = []

        class Tracked(experiment.Controller):
            def observe(self, obs, previous):
                events.append(("observe", int(obs[0][0, 0, 0]), previous))
                return super().observe(obs, previous)

            def choose(self, obs, previous):
                events.append(("choose", int(obs[0][0, 0, 0]), previous))
                return super().choose(obs, previous)

        path = self.folder / "probe.av.gz"
        prefix = (experiment.LEFT, ("USE", "ATTACK"))
        expected = [("observe", 1, ()), ("observe", 71, experiment.LEFT),
                    ("choose", 141, ("ATTACK", "USE")), ("observe", 141, ("ATTACK", "USE"))]
        with patch.object(experiment, "Controller", Tracked):
            result = experiment.capture(FakeEngine(), path, 1, 3, "probe", None, {}, prefix=prefix)
            self.assertEqual(events, expected)
            self.assertEqual(result["policy"], {"prefix": 2, "probe": 1})
            self.assertEqual((result["steps"], result["status"]), (3, "cut"))
            events.clear()
            self.assertEqual(experiment.audit(path, None), 3)
            self.assertEqual(events, expected)
        info = stream.header(path)
        self.assertEqual(info["prefix"], [list(experiment.LEFT), ["ATTACK", "USE"]])
        info["prefix"][0] = []
        with patch.object(experiment, "header", return_value=info):
            with self.assertRaisesRegex(ValueError, "mismatch at tic 7"):
                experiment.audit(path, None)

    def test_repeat_starts_after_shared_prefix_and_audits_against_demo(self):
        path = self.folder / "repeat.av.gz"
        prefix = (experiment.LEFT, ())
        demo = (experiment.GO, experiment.USE)
        result = experiment.capture(FakeEngine(), path, 1, 5, "repeat", None, {},
                                    repeat=demo, prefix=prefix)
        self.assertEqual(result["policy"], {"prefix": 2, "repeat": 3})
        self.assertEqual(tuple(row[2] for row in stream.packets(path)), prefix + demo + ((),))
        self.assertEqual(experiment.audit(path, None, repeat=demo), 5)
        with self.assertRaisesRegex(ValueError, "original button sequence"):
            experiment.audit(path, None)
        with self.assertRaisesRegex(ValueError, "mismatch at tic 15"):
            experiment.audit(path, None, repeat=demo[::-1])

    def test_prefix_respects_cap_and_terminal_even_before_first_choice(self):
        for cap, steps, status in ((2, 2, "cut"), (15, 12, "death")):
            path = self.folder / f"short-{cap}.av.gz"
            result = experiment.capture(FakeEngine(), path, 2, cap, "probe", None, {},
                                        prefix=(experiment.GO,) * 13)
            self.assertEqual(result["policy"], {"prefix": steps})
            self.assertEqual(result["status"], status)
            self.assertEqual(experiment.audit(path, None), steps)

    def test_invalid_forced_runs_fail_before_reset(self):
        engine = FakeEngine()
        path = self.folder / "invalid.av.gz"
        for mode, length, reason in (("human", 1, "spectator"), ("repeat", 1, "original"),
                                     ("probe", 500, "header limit")):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, reason):
                experiment.capture(engine, path, 1, 500, mode, None, {},
                                   prefix=(experiment.GO,) * length)
        self.assertEqual(engine.resets, [])
        self.assertFalse(path.exists())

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
