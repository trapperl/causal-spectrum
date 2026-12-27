"""Experiment 152 orchestration. No real drawings, RNG streams or external files."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from binary import prepare152 as prep, session152


class SourceTest(unittest.TestCase):
    def test_training_development_and_overlap_rows(self):
        cfg = prep.settings(True)
        x = np.random.default_rng(510).integers(256, size=(2168, 784), dtype=np.uint8)
        x[:, :2] = [99, 100]
        with patch.object(np, "load", return_value=x):
            ordered, clean = prep.training(Path("."), cfg)
            train, unused = prep.banks(Path("."), cfg)
        for i in range(10):
            ids = np.random.default_rng(i).permutation(len(x))
            for bank, chosen in ((ordered, np.sort(ids[1400:1912])), (clean, ids[1000:1040]),
                                 (train, ids[1400:1912]), (unused, ids[1912:2168])):
                np.testing.assert_array_equal(bank[i], x[chosen].reshape(-1, 28, 28) >= 100)
        with patch.object(np, "load", return_value=x[:-1]), self.assertRaises(ValueError):
            prep.training(Path("."), cfg)

    def test_nearest_populated_style_ties_and_rational_distance(self):
        n = np.tile([0, 4, 6, 3], (10, 1))
        ink = np.zeros((10, 4, 28, 28), np.int32)
        ink[:, 1, 1, 1] = 2
        ink[:, 2, 1, 1] = 3
        ink[:, 3, 2, 1] = 2
        x = np.zeros((10, 3, 28, 28), np.uint8)
        x[:, 1, 1, 1] = 1
        x[:, 2, 2, 1] = 1
        np.testing.assert_array_equal(prep.nearest_styles(x, n, ink), np.tile([1, 1, 3], (10, 1)))
        n[4] = 0
        with self.assertRaises(ValueError):
            prep.nearest_styles(x, n, ink)


class MockGenerator:
    """A zero-valued generator for exercising both branches without Torch."""
    version, peak = "fixture", 0

    def __init__(self, data, styles):
        self.styles = np.zeros(data.shape[:2], dtype=int)
        self.counts = np.ones((10, 1), dtype=int)
        self.ink = np.zeros((10, 1, 28, 28), dtype=np.int32)
        self.seeds = []
        self.released = False

    def draw(self, attempts, seed):
        if self.released:
            raise AssertionError("generator already released")
        self.seeds.append(seed)
        return (np.zeros((10, attempts, 28, 28), np.uint8), np.zeros((10, attempts), dtype=int))

    def release(self):
        self.released = True


def mock_fit(folder, *args):
    folder.mkdir()
    (folder/"counts.npz").write_bytes(b"test manifest")


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)/"test"
        self.clean = np.zeros((10, 40, 28, 28), np.uint8)
        self.model = MockGenerator(self.clean, 1)
        self.active = self.recovers = True
        self.enterContext(patch.object(prep, "training", return_value=(self.clean, self.clean)))
        self.enterContext(patch.object(prep, "Generator", return_value=self.model))
        self.enterContext(patch.object(prep.repair152, "fit", mock_fit))
        self.enterContext(patch.object(prep.repair152, "apply", self.apply))
        self.enterContext(patch.object(prep, "banks", return_value=(self.clean[:, :2], self.clean[:, :1])))
        self.judge = self.enterContext(patch.object(prep.judge146, "make_judge"))
        self.judge.return_value.predict.side_effect = lambda x: np.full(len(x), -1, dtype=int)

    def apply(self, folder, pages, styles):
        self.assertFalse(pages.flags.writeable)
        self.assertFalse(styles.flags.writeable)
        out = np.broadcast_to(pages, (2, 2, *pages.shape)).copy()
        old = len(self.model.seeds) == 1
        end = pages.shape[1]-40 if old else pages.shape[1]
        if self.active:
            out[0, 1, :, :end, 0, :8] = 1
        if old and self.recovers:
            out[0, 1, :, end:] = 0
        return out

    def test_activity_failure_is_completed_without_deck(self):
        self.active = False
        receipt = prep.run(Path("."), self.out)
        self.assertEqual(receipt["status"], "stopped")
        self.assertTrue(receipt["recovery_passed"])
        self.assertFalse(receipt["activity_passed"])
        self.verify_stopped()
        with self.assertRaises(FileExistsError):
            prep.run(Path("."), self.out)

    def test_damage_failure_even_with_many_changes(self):
        self.recovers = False
        receipt = prep.run(Path("."), self.out)
        self.assertEqual(receipt["status"], "stopped")
        self.assertFalse(receipt["recovery_passed"])
        self.assertTrue(receipt["activity_passed"])
        self.verify_stopped()

    def verify_stopped(self):
        self.assertTrue(self.model.released)
        self.assertEqual(self.model.seeds, [151001])
        self.assertFalse((self.out/"fresh-local.npz").exists())
        self.assertFalse((self.out/"session").exists())
        self.judge.assert_not_called()
        gate = json.loads((self.out/"development.json").read_text())
        self.assertFalse(prep.metrics152.validate_gate(gate))
        # Flipping the flags on a saved failure must not unlock fresh draws.
        gate.update(passed=True, activity_passed=True, recovery_passed=True)
        prep.session151._save(self.out/"development.json", gate)
        with self.assertRaises(ValueError):
            prep.prepare_deck(Path("."), self.out, prep.settings(), self.model,
                              prep._frozen(self.out/"tables"), gate)

    def test_smoke_never_issues_cards(self):
        receipt = prep.run(Path("."), self.out, smoke=True)
        self.assertEqual(receipt["status"], "smoke")
        self.assertEqual(self.model.seeds, [152501])
        self.assertEqual(receipt["cards"], 0)
        self.assertIsNone(receipt["final_seed_used"])
        self.assertFalse((self.out/"session").exists())
        self.judge.assert_not_called()

    def test_both_checks_required_then_private_lock_before_scoring(self):
        plan = session152.plan
        def checked_plan(n):
            self.assertEqual(self.model.seeds, [151001])
            gate = json.loads((self.out/"development.json").read_text())
            self.assertTrue(prep.metrics152.validate_gate(gate))
            return plan(n)
        with patch.object(session152, "plan", checked_plan):
            receipt = prep.run(Path("."), self.out)
        self.assertEqual(receipt["status"], "ready")
        self.assertEqual(receipt["cards"], 140)
        self.assertEqual(self.model.seeds, [151001, 152001])
        self.assertTrue(self.model.released)
        self.assertNotIn("labels", json.dumps(receipt))
        study = self.out/"session"
        app = session152.Session(study)
        state = app.state()
        for i in range(140):
            self.assertFalse(state["locked"])
            self.assertEqual(state["completed"], i)
            self.assertNotIn("scores", state)
            if i == 139:
                with self.assertRaises(ValueError):
                    session152.score(study)
                self.assertFalse((study/"summary.json").exists())
            state = app.answer(state["id"], -1)
        self.assertTrue(state["locked"])
        self.assertEqual(state["primary"]["p"], 1)
        summary = json.loads((study/"summary.json").read_text())
        self.assertEqual(summary["automatic"]["stages"]["earlier"]["attempts"], 800)
        self.assertEqual(summary["rating"]["by_source"]["draft"]["owner"]["abstentions"], 70)
        self.assertEqual(summary["rating"]["by_source"]["surrounding"]["cards"], 70)
        self.assertEqual(session152.Session(study).state(), state)

    def test_manifest_change_refused_before_application(self):
        mock_fit(self.out)
        signature = prep._frozen(self.out)
        (self.out/"counts.npz").write_bytes(b"different")
        with self.assertRaises(ValueError):
            prep._revise(self.out, signature, self.clean, self.model.styles)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the PyTorch picture environment")
class ReplayTest(unittest.TestCase):
    def test_original_and_sampled_styles_match(self):
        import torch
        from binary.picture_memory import Memory
        rng = np.random.default_rng(931)
        x = torch.tensor(rng.integers(2, size=(40, 8, 8)), dtype=torch.uint8)
        y = torch.arange(10).repeat_interleave(4)
        m = Memory(10, 3, size=8, device="cpu")
        with patch.object(m, "sort_styles", return_value=torch.tensor([0, 2, 0, 0]*10)):
            m.learn(x, y)
        drawings, ids = prep.replay(m, 4, 931)
        np.testing.assert_array_equal(drawings.reshape(-1, 8, 8), m.draw(y, seed=931, firm=1.4).numpy())
        stream = torch.Generator().manual_seed(931)
        expected = torch.multinomial(m.often.reshape(10, 3)[y].float(), 1, generator=stream)
        np.testing.assert_array_equal(ids, expected.numpy().reshape(10, 4))
        with patch.object(m, "draw", return_value=torch.full((40, 8, 8), 2)):
            with self.assertRaisesRegex(RuntimeError, "replay mismatch"):
                prep.replay(m, 4, 931)
