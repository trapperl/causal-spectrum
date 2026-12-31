"""End-to-end CPU checks of the paired early comparisons and timing budget."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from ..qwen177 import tapes
from ..qwen177.source import CONFIG
from ..qwen177.structure import DOWN, GATE, UP, Plan
from ..qwen177.test_engine import Tiny, small
from ..qwen178.test_job import Fixture
from . import guard, quick
from .engine import Model


class QuickTests(unittest.TestCase):
    def setUp(self):
        self.cfg = small()
        self.full = Model(Tiny(self.cfg), Plan(self.cfg), None)
        rng = np.random.default_rng(180)
        ids = rng.integers(0, self.cfg["vocab_size"], size=(80, 8))
        self.familiar, self.aux, self.fresh = np.split(ids, [16, 64])

    def fixture(self):
        job = Fixture()
        self.addCleanup(job.tmp.cleanup)
        job.m.update(prior_s=177., elapsed_s=30.)
        # Exercise the real combined quota on scratch directories. No previous
        # runner may write an archive or check its own output path here.
        source, prev, out = (job.root / name for name in ("177-qwen", "179-fold", "180-fold"))
        for p in (source, prev, out):
            p.mkdir()
        self.enterContext(patch.multiple(guard, SOURCE=source, PREVIOUS=prev, OUT=out))
        job.root = out
        return job

    def compare(self):
        job = self.fixture()
        quick.compare(job, self.full, self.familiar, self.aux, self.fresh)
        self.assertFalse(job.private)
        report = job.m["quick"]
        public = json.dumps(report, allow_nan=False)
        for private in ("witness_masks", "source_manifest", "mlp_anchors", "targets",
                        "logits", "tokens", str(job.root)):
            self.assertNotIn(json.dumps(private), public)
        for parent in (guard.SOURCE, guard.PREVIOUS):
            self.assertFalse(list(parent.iterdir()))
        banks = {f.relative_to(job.root): f.read_bytes() for f in job.root.rglob("*.npz")}
        self.assertEqual(len(banks), self.cfg["num_hidden_layers"]+1)
        return report, banks

    def test_paired_matrix_and_bf16_controls(self):
        report, _ = self.compare()
        self.assertTrue(report["replay_exact"])
        self.assertEqual(len(report["screens"]), 3)
        for screen in report["screens"]:
            self.assertEqual(screen["worse_groups_max"], 0)
        expected = {(n, k, mode, sample, method)
                    for n, k in ((1, 1), (1, 8), (3, 8))
                    for mode in ("fold", "padded")
                    for sample in ("familiar", "fresh")
                    for method in (("delete", "179", "180") if n == 1 else ("delete", "180"))}
        trials = {(r["suffix_layers"], r["cut"], r["layout"], r["sample"], r["fitter"]): r
                  for r in report["trials"]}
        self.assertEqual(len(report["trials"]), len(expected))
        self.assertEqual(set(trials), expected)
        wins = 0
        for sample in ("familiar", "fresh"):
            fp, bf = report[sample]["fp32"], report[sample]["bf16"]
            self.assertEqual((fp["prefixes"], bf["prefixes"]), (96, 96))
            self.assertGreater(report[sample]["original_read_shift"]["tv_mean"], 0.)
            self.assertLess(fp["rounding_tv_mean"], bf["rounding_tv_mean"])
        for key, r in trials.items():
            n, k, layout, sample, method = key
            with self.subTest(key=key):
                self.assertEqual(r["prefixes"], 96)
                self.assertEqual(r["strict_tv_vetoes"] - r["rounding_rescues"], r["tv_vetoes"])
                self.assertEqual(r["against_bf16_original"]["prefixes"], 96)
                self.assertEqual(r["bf16"]["prefixes"], 96)
                self.assertEqual(r["tv_vetoes"] - r["bf16"]["tv_vetoes"],
                                 r["only_fp32_vetoes"] - r["only_bf16_vetoes"])
                if sample == "familiar":
                    self.assertEqual((r["fit_prefixes"], r["confirm_prefixes"]), (48, 48))
                    self.assertAlmostEqual((r["fit_tv_mean"] + r["confirm_tv_mean"])/2, r["tv_mean"])
                    self.assertLessEqual(r["confirmation_vetoes"], r["tv_vetoes"])
                else:
                    self.assertNotIn("confirmation_vetoes", r)
                saved = 6 * self.cfg["hidden_size"] * n * k
                overhead = n*((self.cfg["intermediate_size"]+7)//8) if layout == "padded" else 0
                self.assertEqual(r["tensor_bytes"], self.full.nbytes-saved)
                self.assertEqual(r["net_saved_bytes"], saved-overhead)
                if method == "delete":
                    self.assertEqual(r["corrected_elements"], 0)
                    continue
                control = trials[key[:-1]+("delete",)]
                self.assertEqual(r["gain_tv"], control["tv_mean"]-r["tv_mean"])
                self.assertEqual(r["gain_kl"], control["kl_mean_nats"]-r["kl_mean_nats"])
                self.assertLessEqual(r["shared_delete_vetoes"], min(r["tv_vetoes"], control["tv_vetoes"]))
                if not r["corrected_elements"]:
                    self.assertEqual(r["same_as_delete_rows"], 96)
                win = (method == "180" and sample == "fresh" and r["corrected_elements"] > 0
                       and not r["tv_vetoes"] and r["gain_tv"] > 0 and r["gain_kl"] > 0)
                self.assertEqual(r["repair_win"], win)
                wins += int(win)
        self.assertEqual(report["fresh_wins"], wins)
        quick.verify(report, self.cfg)
        for edit in ("missing", "duplicate", "bf16", "early_bf16", "replay"):
            broken = json.loads(json.dumps(report))
            rows = broken["trials"]
            if edit == "missing":
                rows.pop()
            elif edit == "duplicate":
                rows[-1] = rows[0]
            elif edit == "bf16":
                del next(r for r in rows if r["fitter"] == "delete")["bf16"]
            elif edit == "early_bf16":
                del next(r for r in rows if r["fitter"] == "180" and r["suffix_layers"] == 1)["bf16"]
            else:
                broken["replay_exact"] = False
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                quick.verify(broken, self.cfg)

    def test_expected_full_geometry(self):
        local, broad = quick.steps_for(CONFIG)
        self.assertEqual(local, [(1, 1), (1, 8), (1, 128), (1, 1024)])
        self.assertEqual(broad, [(64, 1024), (64, 24064)])
        self.assertEqual(12*len(local)+8*len(broad), 64)

    def test_changing_fresh_and_confirmation_cannot_change_the_bank(self):
        original, files = self.compare()
        self.fresh[:] = (self.fresh+1) % self.cfg["vocab_size"]
        fresh, second = self.compare()
        self.assertEqual(files, second)
        self.assertEqual(original["screens"], fresh["screens"])
        self.assertEqual([r for r in original["trials"] if r["sample"] == "familiar"],
                         [r for r in fresh["trials"] if r["sample"] == "familiar"])
        self.assertNotEqual(original["fresh"], fresh["fresh"])
        self.familiar[8:] = (self.familiar[8:]+1) % self.cfg["vocab_size"]
        changed, third = self.compare()
        self.assertEqual(files, third)
        self.assertNotEqual(fresh["screens"], changed["screens"])

    def test_replay_required_on_both_reads(self):
        original = quick._tail
        for index in (0, 1):
            job = self.fixture()

            def corrupt(*args):
                pair = original(*args)
                pair[index][0, 0] += 1
                return pair

            with patch.object(quick, "_tail", side_effect=corrupt), self.assertRaisesRegex(ValueError, "no-op"):
                quick.compare(job, self.full, self.familiar, self.aux, self.fresh)
            self.assertNotIn("quick", job.m)

    def test_actual_fresh_win_on_exact_duplicate(self):
        self.cfg = small(m=2)
        self.full = Model(Tiny(self.cfg), Plan(self.cfg), None)
        w = self.full.src.layer(2)
        for key in (GATE, UP):
            w[key][1] = w[key][0]
        w[DOWN].fill(.125)
        report, _ = self.compare()
        self.assertGreater(report["fresh_wins"], 0)
        pair = [r for r in report["trials"] if r["suffix_layers"] == 1
                and r["layout"] == "padded" and r["fitter"] == "180"]
        self.assertEqual(len(pair), 2)
        for row in pair:
            self.assertEqual(row["tv_vetoes"], 0)
            self.assertGreater(row["gain_kl"], 0.)
            self.assertGreater(row["gain_tv"], 0.)
            self.assertEqual(row["repair_win"], row["sample"] == "fresh")

    def test_bf16_tie_rounding(self):
        y = np.array([[1., 1+2**-8, 1+3*2**-8, -1-3*2**-8]], dtype=np.float32)
        values = quick._bf16(y, np.eye(4, dtype=np.float32))
        np.testing.assert_array_equal(values, [[1., 1., 1+2**-6, -1-2**-6]])

    def test_projection_includes_advance_time_and_no_fit_written(self):
        job = self.fixture()
        starts = np.repeat(self.familiar, tapes.DRAWS, axis=0)
        quick.benchmark(job, self.full, starts, self.aux)
        m = job.m
        for key in ("pass_s", "bf16_pass_s", "fit_layer_s"):
            self.assertGreater(m[key], 0.)
        passes = 5*len(quick.schedule(self.cfg)) + 14 + 2*tapes.STEPS + 3*tapes.GENERATE + 10
        self.assertEqual(m["budgeted_traversals"], passes)
        self.assertAlmostEqual(m["estimated_s"], 1.4*(m["pass_s"]*passes+3*m["fit_layer_s"])+600)
        job.m["prior_s"] = guard.LIMIT_S - job.m["elapsed_s"] - 599.
        with self.assertRaises(TimeoutError):
            quick.benchmark(job, self.full, starts, self.aux)
        self.assertFalse(job.private)
        self.assertFalse(list(job.root.iterdir()))
