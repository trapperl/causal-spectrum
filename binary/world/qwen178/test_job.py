"""Run the actual decision loop without CUDA, downloads or sampled private data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ..qwen177.engine import Model
from ..qwen177.structure import Plan, GATE, UP, DOWN
from ..qwen177.test_engine import Tiny, small
from ..qwen177.test_job import Tokens
from . import guard, job
from .diagnose import PairAudit


class Fixture:
    def __init__(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.private = {}
        self.m = {"total_gpu": 1 << 20}
        self.check = lambda: None
        self.stage = lambda name: None
        self.stop = None

    def save(self, boundary=False):
        json.dumps(self.m, allow_nan=False)
        json.dumps(self.private, allow_nan=False)
        if boundary and self.stop == len(self.m.get("curve", [])):
            raise guard.Pause


class SyntheticTokens(Tokens):
    def decode(self, ids, skip_special_tokens):
        return "ok" if len(ids) else ""


class Integration(unittest.TestCase):
    def setUp(self):
        self.j = Fixture()
        self.addCleanup(self.j.tmp.cleanup)
        self.enterContext(patch.object(guard, "reserve", return_value=0))
        self.enterContext(patch.object(guard, "EXPORT", 0))
        self.src = Tiny(small())
        self.full = Model(self.src, Plan(self.src.config), None)
        self.tok = SyntheticTokens()

    def test_pause_replay_and_audit(self):
        with self.assertRaises(ValueError):
            job._sample(self.j, self.full, self.tok, "held")
        cal = job._sample(self.j, self.full, self.tok, "cal")
        self.j.stop = 2
        with self.assertRaises(guard.Pause):
            job._sweep(self.j, self.full, cal)
        self.j.stop = None
        self.assertEqual(len(self.j.m["curve"]), 2)
        self.assertNotIn("curve_complete", self.j.private)
        with self.assertRaises(ValueError):
            job._sample(self.j, self.full, self.tok, "held")
        job._sweep(self.j, self.full, cal)
        labels = [r["trial"] for r in self.j.m["curve"]]
        self.assertEqual(len(set(labels)), len(labels))
        self.assertEqual(self.j.m["first_veto"], 0)
        self.assertEqual(self.j.private["frozen"], -1)
        self.assertTrue(self.j.private["witnesses"])
        self.assertEqual(self.j.m["full_repeat"]["exact_logodds_vetoes"], 0)
        self.assertNotIn("witness_masks", json.dumps(self.j.m))
        self.assertTrue(self.j.private["witness_masks"])
        held = job._sample(self.j, self.full, self.tok, "held")
        plan = job._sealed(self.j.root, self.src.config, self.j.private)
        job._evaluate(self.j, self.full, self.tok, held, plan)
        self.assertEqual(self.j.m["structured"]["kl_max_nats"], 0.)
        self.assertTrue(self.j.m["held_pass"])
        self.assertFalse(self.j.m["passed_tested_scope"])
        self.assertEqual(self.j.m["generation"]["structured"]["matching_tokens"], 8)

    def test_duplicate_survives_and_beats_deletion(self):
        src = Tiny(small(m=2))
        w = src.layer(2)
        for key in (GATE, UP):
            w[key][1] = w[key][0]
        w[DOWN][:, 0] = w[DOWN][:, 1] = .125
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
        self.assertTrue(self.j.m["held_pass"])
        self.assertEqual(self.j.m["generation"]["structured"]["matching_tokens"], 8)

    def test_verify_bank_on_resume(self):
        ids = np.tile(np.arange(24), (4, 1))
        job._bank(self.j, self.full, ids, [(1, 1)])
        ids[:, 5] = 0
        with self.assertRaisesRegex(ValueError, "original layouts changed"):
            job._bank(self.j, self.full, ids, [(1, 1)])

    def test_residual_observation_only(self):
        ids = np.arange(32).reshape(4, 8)
        observer = PairAudit(self.full.plan, 2)
        scored, = self.full.forecasts([ids], 0, 8, observer)
        summary = observer.summary()
        json.dumps(summary, allow_nan=False)
        self.assertIn("candidates", summary)
        np.testing.assert_array_equal(scored, self.full.predict(ids, 0, 8))
