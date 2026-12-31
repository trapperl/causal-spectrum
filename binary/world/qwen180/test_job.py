"""Test sampling, data isolation, checkpoint boundaries and decision on CPU."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from ..qwen177 import tapes
from ..qwen177.structure import Plan, GATE, UP, DOWN
from ..qwen177.test_engine import Tiny, small
from ..qwen178.test_job import Fixture, SyntheticTokens
from .engine import Model
from . import guard, job, contexts


class Tokenizer(SyntheticTokens):
    def encode(self, stem, add_special_tokens):
        other = contexts.SUPPORT + contexts.SCREEN + contexts.FRESH
        if stem in other:
            i = other.index(stem)
            return [36 + i//32, i % 32] + [i % 41]*6
        return super().encode(stem, add_special_tokens)


class Integration(unittest.TestCase):
    def setUp(self):
        self.j = Fixture()
        self.addCleanup(self.j.tmp.cleanup)
        self.enterContext(patch.object(guard, "reserve", return_value=0))
        self.enterContext(patch.object(guard, "EXPORT", 0))
        self.src = Tiny(small())
        self.full = Model(self.src, Plan(self.src.config), None)
        self.tok = Tokenizer()
        self.aux = contexts.batches(self.tok)[1]

    def test_pause_seal_and_rejection(self):
        with self.assertRaises(ValueError):
            job._sample(self.j, self.full, self.tok, "held")
        cal = job._sample(self.j, self.full, self.tok, "cal")
        self.j.stop = 2
        with self.assertRaises(guard.Pause):
            job._sweep(self.j, self.full, cal, self.aux)
        self.j.stop = None
        self.assertEqual(len(self.j.m["curve"]), 2)
        with self.assertRaises(ValueError):
            job._sample(self.j, self.full, self.tok, "held")
        job._sweep(self.j, self.full, cal, self.aux)
        labels = [r["trial"] for r in self.j.m["curve"]]
        self.assertEqual(len(set(labels)), len(labels))
        self.assertTrue(self.j.private["witnesses"])
        self.assertNotIn("witness_masks", json.dumps(self.j.m))
        self.assertTrue(self.j.private["witness_masks"])
        self.assertEqual(self.j.m["full_repeat"]["exact_logodds_vetoes"], 0)
        conflict = self.j.m.pop("conflict")
        job._conflict(self.j, job.schedule(self.src.config))
        self.assertEqual(self.j.m["conflict"], conflict)
        self.assertEqual(len(conflict["comparisons"]), 4)
        self.assertIn("transfer_error_mean", conflict["screen"])
        for r in conflict["comparisons"]:
            self.assertEqual(r["fit_prefixes"], 256)
            self.assertEqual(r["confirm_prefixes"], 256)
            self.assertAlmostEqual(.5*(r["fit_tv_mean"]+r["confirm_tv_mean"]), r["tv_mean"])
        plan = job._sealed(self.j.root, self.src.config, self.j.private)
        held = job._sample(self.j, self.full, self.tok, "held")
        job._evaluate(self.j, self.full, self.tok, held, plan)
        self.assertFalse(self.j.m["passed_tested_scope"])

    def test_duplicate_transfers_on_fresh_held_split(self):
        src = Tiny(small(m=2))
        w = src.layer(2)
        for key in (GATE, UP):
            w[key][1] = w[key][0]
        w[DOWN][:] = .125
        model = Model(src, Plan(src.config), None)
        cal = job._sample(self.j, model, self.tok, "cal")
        job._sweep(self.j, model, cal, self.aux)
        self.assertEqual(self.j.private["frozen"], 0)
        held = job._sample(self.j, model, self.tok, "held")
        plan = job._sealed(self.j.root, src.config, self.j.private)
        job._evaluate(self.j, model, self.tok, held, plan)
        self.assertEqual(model.plan.nbytes-plan.nbytes, 72)
        self.assertGreaterEqual(self.j.m["net_saved_bytes"], 71)
        self.assertGreater(self.j.m["matched_deletion"]["tv_vetoes"], 0)
        self.assertTrue(self.j.m["positive_saving"])
        self.assertTrue(self.j.m["held_repair_win"])
        self.assertEqual(self.j.m["generation"]["structured"]["matching_tokens"], 8)

    def test_resume_during_fit_and_verify_layouts(self):
        cal = job._sample(self.j, self.full, self.tok, "cal")
        steps = job.schedule(self.src.config)
        self.j.stop = 0
        with self.assertRaises(guard.Pause):
            job._bank(self.j, self.full, cal, steps, self.aux)
        self.assertEqual(self.j.m["layers_ready"], 1)
        self.j.stop = None
        job._bank(self.j, self.full, cal, steps, self.aux)
        self.assertEqual(self.j.m["layers_ready"], 3)
        self.assertNotIn("partial", self.j.private)
        cal[:, 5] = 0
        with self.assertRaisesRegex(ValueError, "original layouts changed"):
            job._bank(self.j, self.full, cal, steps, self.aux)

    def test_held_stem_overlap_rejected_before_sampling(self):
        class BadTokens(Tokenizer):
            def encode(self, stem, add_special_tokens):
                if stem == tapes.UNSEEN[0]:
                    stem = contexts.SCREEN[0]
                return super().encode(stem, add_special_tokens)

        self.j.private.update(frozen=-1, curve_complete=True, cal=tapes.prompts(self.tok, tapes.STEMS))
        with patch.object(tapes, "sample") as sample, self.assertRaisesRegex(ValueError, "overlapping"):
            job._sample(self.j, self.full, BadTokens(), "held")
        sample.assert_not_called()
