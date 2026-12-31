"""Integration tests with no external model, tokenizer or files."""
from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch

import numpy as np

from ..qwen177.engine import block
from ..qwen177.structure import Plan, EMBED, PRE, POST, QN, KN
from ..qwen177.test_engine import Tiny, small
from ..qwen180.engine import Model
from . import quick
from .engine import (PATHS, GROUPS, _store, apply_layer,
                     keep_norms, linear, factor_bytes)
from .fit import Unsupported


class Record:
    def __init__(self):
        self.m, self.private, self.saved = {}, {}, []

    def check(self):
        pass

    def stage(self, name):
        self.m["stage"] = name
        self.save()

    def save(self):
        self.saved.append(json.loads(json.dumps(self.m, allow_nan=False)))
        json.dumps(self.private, allow_nan=False)


def fixture(device=None):
    cfg = small(16, 4, 32)
    src = Tiny(cfg)
    if device is not None:
        import torch
        src.w = {k: torch.as_tensor(v, device=device, dtype=torch.bfloat16)
                 for k, v in src.w.items()}
    rng = np.random.default_rng(181)
    return (Model(src, Plan(cfg), device), rng.integers(0, 41, (4, 19)),
            rng.integers(0, 41, (3, 12)))


def _run(device=None):
    full, discovery, evaluation = fixture(device)
    rec = Record()
    quick.compare(rec, full, discovery, evaluation, 3, 3)
    rec.save()
    if full.src.reads != full.plan.layers * 2:
        raise AssertionError("extra traversal")
    if not rec.m["cached_replay"] or not rec.m["stream_replay"]:
        raise AssertionError("missing replay")
    return rec, full


class QuickTests(unittest.TestCase):
    def test_complete_balanced_and_private(self):
        rec, full = _run()
        self.assertEqual(rec.m["scored_sites"], 24)
        self.assertTrue(any("final" in row and not row["streamed_layers"] for row in rec.saved))
        self.assertFalse(rec.m["resident_tested"])
        for scope in ("final", "whole"):
            s = rec.m[scope]
            self.assertEqual(s["diagnostic"], scope == "whole")
            for arm, mode in PATHS:
                r = s["rows"][arm+"_"+mode]
                self.assertEqual(r["prefixes"], 24)
                self.assertIn("historical_read", r)
                self.assertEqual("storage_shift" in r, mode == "fp32")
                self.assertEqual(len(rec.private["conflicts"][scope][arm+"_"+mode]),
                                 r["tv_vetoes"])
            self.assertFalse(s["walk_win"])
        self.assertNotEqual(rec.m["whole"]["rows"], rec.m["final"]["rows"])
        for key in ("evaluation", "discovery", "conflicts"):
            self.assertNotIn(key, rec.m)
            self.assertIn(key, rec.private)
        for item in rec.m["fits"].values():
            self.assertEqual(set(item["qkv"]["errors"]), {"q", "k", "v", "group"})
            self.assertEqual(set(item["gate_up"]["errors"]), {"gate", "up", "group"})
            for group in ("qkv", "out", "gate_up", "down"):
                self.assertAlmostEqual(item[group]["errors"]["group"]["svd_fp32"],
                                       item[group]["svd"]["relative_tail"], places=5)
        del rec.m["whole"]["rows"]["svd_fp32"]
        with self.assertRaisesRegex(ValueError, "incomplete paired scores"):
            quick.verify(rec, full.plan, 24, 3)

    def test_evaluation_cannot_change_fits(self):
        full, discovery, evaluation = fixture()
        rec, other = Record(), Record()
        before = {k: v.copy() for k, v in full.src.w.items()}
        with patch.object(quick, "fit_layer", wraps=quick.fit_layer) as fit:
            quick.compare(rec, full, discovery, evaluation, 3, 3)
            self.assertEqual(fit.call_count, 3)
        quick.compare(other, full, discovery, (evaluation+3) % 41, 3, 3)
        for s in (rec, other):
            for data in s.m["fits"].values():
                del data["seconds"]
        self.assertEqual(rec.m["fits"], other.m["fits"])
        self.assertNotEqual(rec.m["whole"], other.m["whole"])
        for key, value in before.items():
            np.testing.assert_array_equal(value, full.src.w[key])

    def test_second_traversal_no_op_and_unsupported(self):
        full, discovery, evaluation = fixture()
        rec = Record()
        original = full.src.get
        count = 0

        def change(key, device):
            nonlocal count
            result = original(key, device)
            if key == EMBED:
                count += 1
                if count == 2:
                    return result + .25
            return result

        with patch.object(full.src, "get", side_effect=change):
            with self.assertRaisesRegex(ValueError, "original inputs changed"):
                quick.compare(rec, full, discovery, evaluation, 3, 3)
        self.assertIn("final", rec.m)
        self.assertNotIn("whole", rec.m)
        with self.assertRaises(Unsupported):
            quick.compare(Record(), full, discovery*0, evaluation, 3, 3)
        with self.assertRaises(ValueError):
            quick.compare(Record(), full, discovery, evaluation[:, :-1], 3, 3)

    def test_exact_cached_noop_is_required(self):
        full, discovery, evaluation = fixture()
        rec = Record()
        with patch.object(quick, "_same", return_value=False), \
                patch.object(quick, "fit_layer") as fit:
            with self.assertRaisesRegex(ValueError, "cached no-op"):
                quick.compare(rec, full, discovery, evaluation, 3, 3)
            fit.assert_not_called()

    def test_independent_dense_decoder(self):
        full, _, evaluation = fixture()
        p = full.plan
        w = full.src.layer(1)
        norms = keep_norms(w)
        self.assertEqual(set(norms), {PRE, POST, QN, KN})
        x = full.src.w[EMBED][evaluation[:, :-1]]
        rng = np.random.default_rng(42)
        factors, dense = [], dict(norms)
        for group in GROUPS:
            left = rng.normal(0., .25, (sum(len(w[k]) for k in group), 7)).astype(np.float32)
            right = rng.normal(0., .25, (7, w[group[0]].shape[1])).astype(np.float32)
            factors.append((left, right))
            offset = 0
            for key in group:
                dense[key] = (left @ right)[offset:offset+len(w[key])]
                offset += len(w[key])
        got = apply_layer(p, 1, norms, x, factors, "fp32")
        ref = block(p, 1, dense, x)
        np.testing.assert_allclose(got, ref, atol=2e-5, rtol=0.)
        self.assertFalse(np.array_equal(got, block(p, 1, w, x)))

    def test_measure_both_factors_and_reject_missing_or_unequal(self):
        pair = np.zeros((7, 3)), np.zeros((3, 9))
        paths = {path: (pair,)*4 for path in PATHS}
        self.assertEqual(factor_bytes(paths), 4*2*3*(7+9))
        paths["svd", "bf16"] = ((pair[0][:-1], pair[1]),)*4
        with self.assertRaises(ValueError):
            factor_bytes(paths)
        del paths["svd", "bf16"]
        with self.assertRaises(ValueError):
            factor_bytes(paths)

    def test_intermediate_is_rounded(self):
        x = _store(np.array([[1., 1.]]))
        r = _store(np.array([[1., 2.**-9], [1., 0.]]))
        l = _store(np.array([[1., -1.]]))
        self.assertEqual(linear(x, (l, r), "bf16").item(), 0.)
        self.assertEqual(linear(x, (l, r), "fp32").item(), 2.**-9)


def parity(device="cpu"):
    """Exercise actual BF16 storage, both multiplies and the streamed paired path."""
    import torch
    with torch.inference_mode():
        x = torch.ones((1, 2), dtype=torch.bfloat16, device=device)
        r, l = x.new_tensor([[1., 2.**-9], [1., 0.]]), x.new_tensor([[1., -1.]])
        if (linear(x, (l, r), "bf16").item() != 0.
                or linear(x, (l.float(), r.float()), "fp32").item() != 2.**-9):
            raise AssertionError("wrong intermediate rounding")
        rec, full = _run(device)
        cfg = full.plan
        w = full.src.layer(0)
        # An independent full-width identity right factor should preserve the
        # original group outputs. Use exactly representable selector matrices.
        factors = []
        for group in GROUPS:
            width = w[group[0]].shape[1]
            eye = torch.eye(width, device=device, dtype=torch.bfloat16)
            for key in group:
                w[key] = eye[torch.arange(len(w[key]), device=device) % width]
            factors.append((torch.cat([w[k] for k in group]), eye))
        state = full.src.w[EMBED][:16].reshape(2, 8, cfg.width)
        got = apply_layer(cfg, 0, keep_norms(w), state, factors, "bf16")
        if not torch.equal(got, block(cfg, 0, w, state)):
            raise AssertionError("grouped selector replay differs from decoder")
        if rec.m["streamed_factor_bytes_per_arm"] <= 0:
            raise AssertionError("empty factors")


@unittest.skipUnless(find_spec("torch"), "requires installed PyTorch")
class TorchQuickTests(unittest.TestCase):
    def test_real_storage_and_stream(self):
        parity()
