"""Verify the bank, physical edits, protected source, controls and journal."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ..qwen177.engine import Model
from ..qwen177.source import CONFIG, TENSOR_BYTES
from ..qwen177.structure import DOWN, GATE, UP, Plan
from ..qwen177.test_engine import Tiny, small
from ..qwen178.layout import Padded
from .fold import Builder, FoldPlan, schedule, span_summary


class PhysicalFoldTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = small()
        self.src = Tiny(self.cfg)
        self.ids = np.random.default_rng(179).integers(self.cfg["vocab_size"], size=(5, 9))
        self.steps = [(1, 1), (2, 4), (3, 8)]
        self.full = Plan(self.cfg)

    def build(self, root, ids=None, *, index=None, checkpoint=None):
        root.mkdir(exist_ok=True)
        reserve = []
        start = 0 if index is None else len(index["files"])
        observer = Builder(self.cfg, 3, root, reserve.append, steps=self.steps,
                           index=index, checkpoint=checkpoint)
        batch = self.ids if ids is None else ids
        logits, = Model(self.src, self.full, None).forecasts([batch], 0, 9, observer)
        self.assertTrue(np.isfinite(logits).all())
        self.assertEqual(len(reserve), len(self.full.layers) - start)
        for i, n in enumerate(reserve, start):
            self.assertLess((root / f"{i}.npz").stat().st_size, n)
        return observer.finish()

    def test_schedule_tensor_cost(self):
        steps = schedule(CONFIG)
        self.assertEqual(steps[0], (1, 1))
        self.assertTrue(all(n <= m and a <= b for (n, a), (m, b) in zip(steps, steps[1:])))
        index = {"files": [None]*64}
        sizes = [FoldPlan(CONFIG, ".", index, n, k).nbytes for n, k in steps]
        self.assertEqual(sizes, [TENSOR_BYTES - 30720*n*k for n, k in steps])
        self.assertTrue(all(a > b for a, b in zip(sizes, sizes[1:])))
        self.assertEqual(sizes[-1], 18_212_497_408)

    def test_physical_fold_and_matched_deletion(self):
        original = {k: v.copy() for k, v in self.src.w.items()}
        index = self.build(self.root)
        cases = [("mlp", n, k) for n, k in self.steps]
        cases.extend((kind, 0, 0) for kind in ("single", "head", "kv"))
        for kind, suffix, cut in cases:
            with self.subTest(kind=kind, suffix=suffix, cut=cut):
                scores = {}
                for mode in ("mask", "delete", "wide_fold", "fold"):
                    p = FoldPlan(self.cfg, self.root, index, suffix, cut, kind, mode)
                    model = Model(self.src, p, None)
                    physical = sum(2*w.size for _, part in model.parts() for w in part.values())
                    self.assertEqual(p.nbytes, physical)
                    if p.wide:
                        self.assertEqual(physical, self.full.nbytes)
                    else:
                        self.assertLess(physical, self.full.nbytes)
                    scores[mode] = model.predict(self.ids, 0, 9)
                    if kind == "mlp" and not p.wide:
                        padded = Padded(model)
                        self.assertEqual(padded.index_bytes, suffix * ((p.m+7)//8))
                        control = "wide_fold" if p.correct else "mask"
                        np.testing.assert_array_equal(padded.predict(self.ids, 0, 9), scores[control])
                for wide, narrow in (("mask", "delete"), ("wide_fold", "fold")):
                    np.testing.assert_allclose(scores[wide], scores[narrow], atol=3e-6, rtol=0)
                self.assertGreater(abs(scores["fold"] - scores["delete"]).max(), 1e-6)
        for key, saved in original.items():
            np.testing.assert_array_equal(self.src.w[key], saved)

    def test_exact_signed_partner_outside_later_cut(self):
        w = self.src.layer(2)
        w[GATE][2] = w[GATE][3]
        w[UP][2] = -w[UP][3]
        w[DOWN][:, 2] = 2.**-12
        w[DOWN][:, 3] = 2.**-11
        index = self.build(self.root)
        with np.load(self.root / "2.npz", allow_pickle=False) as bank:
            np.testing.assert_array_equal(bank["order"][:2], [2, 3])
            np.testing.assert_array_equal(bank["mlp_anchors_1"], [3])
            self.assertNotIn(3, bank["mlp_anchors_4"])
        plan = FoldPlan(self.cfg, self.root, index, 1, 1)
        result = plan.layer(2, w)
        expected = np.delete(w[DOWN], 2, axis=1)
        expected[:, 2] -= w[DOWN][:, 2]
        np.testing.assert_array_equal(result[DOWN], expected)
        self.assertEqual((plan.patched, plan.changed), (plan.width, plan.width))
        summary = span_summary(index, self.steps)
        json.dumps(summary, allow_nan=False)
        self.assertEqual(summary[0]["exact_partners"], 1)
        self.assertEqual(summary[0]["exact_donors"], 1)
        self.assertLess(summary[0]["current_residual_max"], 1e-6)
        self.assertGreater(summary[0]["pinned_residual_max"], .01)
        self.assertLess(summary[0]["all_residual_max"], 1e-6)

    def test_silent_channel_needs_no_writes(self):
        self.src.layer(2)[GATE][5] = 0
        index = self.build(self.root)
        summary = span_summary(index, self.steps)
        self.assertEqual(summary[0]["silent_donors"], 1)
        self.assertEqual(summary[0]["anchors_max"], 0)
        base = Model(self.src, self.full, None).predict(self.ids)
        for mode in ("fold", "delete"):
            p = FoldPlan(self.cfg, self.root, index, 1, 1, mode=mode)
            padded = Padded(Model(self.src, p, None))
            np.testing.assert_array_equal(padded.predict(self.ids), base)
            self.assertEqual((p.patched, p.changed), (0, 0))

    def test_paused_layer_resume_and_digest_check(self):
        snapshots = []

        def checkpoint(index):
            snapshots.append(json.loads(json.dumps(index, allow_nan=False)))
            if len(snapshots) == 2:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.build(self.root, checkpoint=checkpoint)
        self.assertEqual([len(s["files"]) for s in snapshots], [1, 2])
        with (self.root / "1.npz").open("ab") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(ValueError, "changed fold bank"):
            self.build(self.root, index=snapshots[-1])
        plan = FoldPlan(self.cfg, self.root, self.build(self.root / "fresh"), 2, 4)
        with self.assertRaisesRegex(ValueError, "changed fold bank"):
            Model(self.src, plan, None).predict(self.ids)

    def test_resume_reproduces_bank_and_ignores_confirmation(self):
        def checkpoint(index):
            if len(index["files"]) == 1:
                self.saved = json.loads(json.dumps(index, allow_nan=False))
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.build(self.root, checkpoint=checkpoint)
        index = self.build(self.root, index=self.saved)
        ids = self.ids.copy()
        ids[3:] = (ids[3:] + 1) % self.cfg["vocab_size"]
        self.assertEqual(self.build(self.root / "other", ids), index)
