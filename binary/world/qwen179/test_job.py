"""Exercise quick comparison and the full two-split loop on a tiny CPU fixture."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from ..qwen177 import engine, tapes
from ..qwen177.engine import Model
from ..qwen177.structure import Plan, GATE, UP, DOWN
from ..qwen177.test_engine import Tiny, small
from ..qwen178.test_job import Fixture, SyntheticTokens
from . import guard, job, quick


class Integration(unittest.TestCase):
    def setUp(self):
        self.j = Fixture()
        self.j.m["elapsed_s"] = 0
        self.addCleanup(self.j.tmp.cleanup)
        self.enterContext(patch.object(guard, "reserve", return_value=0))
        self.enterContext(patch.object(guard, "EXPORT", 0))
        self.src = Tiny(small())
        self.full = Model(self.src, Plan(self.src.config), None)
        self.tok = SyntheticTokens()
        # NumPy hidden layers stay FP32. Round only the vocabulary read to
        # nearest-even BF16 for this harness. Torch tests use true BF16.
        linear = engine._linear

        def rounded(x, w):
            z = linear(x, w)
            if z.shape[-1] != 41:
                return z
            bits = z.view(np.uint32)
            return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)

        for module in (engine, quick):
            self.enterContext(patch.object(module, "_linear", rounded))

    def test_quick_contrasts_and_cost(self):
        starts = tapes.prompts(self.tok, tapes.STEMS)
        quick.compare(self.j, self.full, starts[::2])
        data = self.j.m["quick"]
        self.assertEqual(data["layouts"]["prefixes"], 96)
        self.assertTrue(data["replay_exact"])
        self.assertEqual((data["fit_rows"], data["confirmation_rows"]), (64, 64))
        self.assertEqual(len(data["trials"]), 12)
        for row in data["trials"]:
            self.assertEqual(row["strict_tv_vetoes"] - row["rounding_rescues"], row["tv_vetoes"])
            self.assertIn("confirm_all_residual", data["spans"][str(row["cut"])])
            if row["fitter"] == "delete":
                self.assertEqual(row["same_as_delete_rows"], 96)
                self.assertEqual(row["corrected_elements"], 0)
        self.assertFalse(self.j.private)
        quick.benchmark(self.j, self.full, starts)
        self.assertGreater(self.j.m["estimated_s"], 600)
        with patch.object(guard, "LIMIT_S", 1), self.assertRaises(TimeoutError):
            quick.benchmark(self.j, self.full, starts)

    def test_noop_required(self):
        ids = tapes.prompts(self.tok, tapes.STEMS)[::2]
        with patch.object(quick, "_tail", return_value=(np.zeros(1), None)):
            with self.assertRaisesRegex(ValueError, "no-op"):
                quick.compare(self.j, self.full, ids)
        self.assertNotIn("quick", self.j.m)

    def test_pause_seal_and_rejection(self):
        with self.assertRaises(ValueError):
            job._sample(self.j, self.full, self.tok, "held")
        cal = job._sample(self.j, self.full, self.tok, "cal")
        self.j.stop = 2
        with self.assertRaises(guard.Pause):
            job._sweep(self.j, self.full, cal)
        self.j.stop = None
        self.assertEqual(len(self.j.m["curve"]), 2)
        with self.assertRaises(ValueError):
            job._sample(self.j, self.full, self.tok, "held")
        job._sweep(self.j, self.full, cal)
        labels = [r["trial"] for r in self.j.m["curve"]]
        self.assertEqual(len(set(labels)), len(labels))
        self.assertTrue(self.j.private["witnesses"])
        self.assertNotIn("witness_masks", json.dumps(self.j.m))
        self.assertTrue(self.j.private["witness_masks"])
        self.assertEqual(self.j.m["full_repeat"]["exact_logodds_vetoes"], 0)
        # A pause at the final curve save may precede the derived summary.
        conflict = self.j.m.pop("conflict")
        job._conflict(self.j, job.schedule(self.src.config))
        self.assertEqual(self.j.m["conflict"], conflict)
        self.assertEqual(len(conflict["comparisons"]), 4)
        self.assertIn("transfer_all_mean", conflict["spans"])
        self.assertIn("stored_transfer_mean", conflict["spans"])
        plan = job._sealed(self.j.root, self.src.config, self.j.private)
        held = job._sample(self.j, self.full, self.tok, "held")
        job._evaluate(self.j, self.full, self.tok, held, plan)
        self.assertFalse(self.j.m["passed_tested_scope"])

    def test_duplicate_reaches_fresh_held_split(self):
        src = Tiny(small(m=2))
        w = src.layer(2)
        for key in (GATE, UP):
            w[key][1] = w[key][0]
        w[DOWN][:] = .125
        model = Model(src, Plan(src.config), None)
        cal = job._sample(self.j, model, self.tok, "cal")
        job._sweep(self.j, model, cal)
        self.assertEqual(self.j.private["frozen"], 0)
        held = job._sample(self.j, model, self.tok, "held")
        plan = job._sealed(self.j.root, src.config, self.j.private)
        job._evaluate(self.j, model, self.tok, held, plan)
        self.assertEqual(model.plan.nbytes-plan.nbytes, 72)
        self.assertGreaterEqual(self.j.m["net_saved_bytes"], 71)
        self.assertGreater(self.j.m["matched_deletion"]["tv_vetoes"], 0)
        self.assertTrue(self.j.m["positive_saving"])
        self.assertEqual(self.j.m["generation"]["structured"]["matching_tokens"], 8)

    def test_resume_during_fit_and_verify_layouts(self):
        cal = job._sample(self.j, self.full, self.tok, "cal")
        steps = job.schedule(self.src.config)
        self.j.stop = 0
        with self.assertRaises(guard.Pause):
            job._bank(self.j, self.full, cal, steps)
        self.assertEqual(self.j.m["layers_ready"], 1)
        self.j.stop = None
        job._bank(self.j, self.full, cal, steps)
        self.assertEqual(self.j.m["layers_ready"], 3)
        self.assertNotIn("partial", self.j.private)
        cal[:, 5] = 0
        with self.assertRaisesRegex(ValueError, "original layouts changed"):
            job._bank(self.j, self.full, cal, steps)
