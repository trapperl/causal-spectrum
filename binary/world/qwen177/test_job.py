"""Exercise tape isolation, private checkpoints, recovery and search together."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import guard, job, local, tapes
from .engine import Model
from .test_engine import Tiny, small
from .structure import Plan


class Tokens:
    def encode(self, s, add_special_tokens):
        return [(tapes.STEMS + tapes.UNSEEN + (tapes.GENERATION,)).index(s)] * tapes.START


class RunnerTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        d = guard.Job(self.root, "download", "pin", {})
        d.save("complete")
        d.close()
        self.j = guard.Job(self.root, "run", "pin", {})
        self.addCleanup(lambda: self.j.close())
        self.j.m["total_gpu"] = 10000

    def test_tape_to_seal(self):
        src = Tiny(small())
        model = Model(src, Plan(src.config), None)
        with self.assertRaises(RuntimeError):
            job._tape(self.j, model, Tokens(), "held")
        cal = job._tape(self.j, model, Tokens(), "cal")
        self.assertEqual(cal.shape, (32, 24))
        job._search(self.j, model, cal)
        cursor = guard.load_state(self.root, "run")
        self.assertEqual(cursor["metrics"]["search"]["status"], "first_change")
        self.assertTrue(cursor["private"]["witnesses"])
        self.assertEqual(cursor["metrics"]["calibration"]["prefixes"], 512)
        held = job._tape(self.j, model, Tokens(), "held")
        tapes.disjoint(held, cal)
        base, noise = job._reference(model, held)
        self.assertFalse(noise.fail(job._score(model, held)).any())
        self.assertEqual(base.shape, (512, 41))
        # Future target perturbations cannot affect their own forecast.
        held[0, -1] = (held[0, -1] + 1) % 41
        np.testing.assert_array_equal(base, job._score(model, held))
        with self.assertRaises(ValueError):
            tapes.disjoint(cal, cal)
        public = json.loads((self.root / "run-metrics.json").read_bytes())
        self.assertEqual(public, self.j.m)
        for key in ("cal", "held", "frozen", "chain", "rejected", "private"):
            self.assertNotIn(key, public)

    def test_cursor_permission_and_reproduction(self):
        with self.assertRaises(BlockingIOError):
            guard.Job(self.root, "run", "pin", {})
        src = Tiny(small())
        model = Model(src, Plan(src.config), None)
        self.j.pause = True
        with self.assertRaises(guard.Pause):
            job._tape(self.j, model, Tokens(), "cal")
        self.j.close()
        with self.assertRaises(ValueError):
            guard.Job(self.root, "run", "other", {}, True)
        self.j = guard.Job(self.root, "run", "pin", {}, True)
        self.assertEqual(self.j.m["cal_steps"], 1)
        resumed = job._tape(self.j, model, Tokens(), "cal")
        direct = tapes.sample(model, tapes.prompts(Tokens(), tapes.STEMS), tapes.CAL, lambda _: None)
        np.testing.assert_array_equal(resumed, direct)
        self.j.close()
        with self.assertRaises(ValueError):
            guard.Job(self.root, "run", "pin", {}, True)

    def test_queries_require_completion(self):
        with self.assertRaises(ValueError):
            local.load(self.root)

    def test_integrity_budget_and_deadline(self):
        with patch.object(guard, "HOST", 1), self.assertRaises(MemoryError):
            self.j.check()
        with patch.dict(guard.LIMIT, run=0), self.assertRaises(TimeoutError):
            self.j.check()
        path = self.root / "run.json"
        path.write_bytes(path.read_bytes().replace(b'"running"', b'"paused"'))
        with self.assertRaises(ValueError):
            guard.load_state(self.root, "run")
