"""Verify the FP32 vocabulary path independently of the decision rule."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ..qwen177 import tapes
from ..qwen177.engine import Model as Original, _norm
from ..qwen177.structure import FINAL, READ, Plan
from ..qwen177.test_engine import Tiny, small
from ..qwen178.fold import _save
from ..qwen179.fold import FoldPlan
from . import engine
from .engine import Model, TILE, execute, readout


def _plans(cfg, root):
    # One dropped final-layer column. The mask is a separate wide control.
    i = cfg["num_hidden_layers"] - 1
    digest = _save(root / f"{i}.npz", dict(order=np.arange(cfg["intermediate_size"]),
                                         mlp_anchors_1=np.array([], dtype=np.int64)))
    index = dict(files=[None]*i + [digest])
    return [FoldPlan(cfg, root, index, 1, 1, mode=m) for m in ("delete", "mask")]


class ReadoutTests(unittest.TestCase):
    def test_tiles_promote_inputs_and_preserve_order(self):
        rng = np.random.default_rng(180)
        x = rng.normal(size=(3, 7, 16)).astype(np.float16)[:, ::2]
        w = rng.normal(size=(2*TILE + 7, 16)).astype(np.float16)
        saved = w.copy()
        expected = x.astype(np.float32).reshape(-1, 16) @ w.astype(np.float32).T
        actual = readout(x, w)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
        np.testing.assert_array_equal(w, saved)
        self.assertTrue((expected != (x @ w.T).reshape(actual.shape)).any())

    def test_invalid_geometry_and_nonfinite_logits(self):
        w = np.ones((4, 2))
        for shape in [(0, 2), (2,), (1, 2, 3)]:
            with self.assertRaises(ValueError):
                readout(np.ones(shape), w)
        with self.assertRaises(FloatingPointError):
            readout(np.array([[np.nan, 0.]]), w)

    def test_auxiliary_runs_first_without_readout_or_layout_changes(self):
        cfg = small()
        src = Tiny(cfg)
        model = Model(src, Plan(cfg), None)
        ids = np.arange(12).reshape(2, 6)
        aux = np.arange(15).reshape(3, 5)
        batches = [ids, np.pad(ids, ((0, 0), (0, 4)))]
        expected = list(model.forecasts(batches, 1, 5))
        tape = []
        list(model.forecasts([aux], observe=lambda i, w, x, y, h, n: tape.append(n)))
        src.reads.clear()
        order = []

        def on_aux(i, w, x, y, h, n):
            np.testing.assert_array_equal(n, tape[i])
            order.append(("aux", i))

        def on_primary(i, w, x, y, h, n):
            self.assertEqual(order[-1], ("aux", i))
            self.assertEqual(x.shape[:2], ids.shape)
            order.append(("primary", i))

        with patch.object(engine, "readout", wraps=readout) as call:
            got = list(model.forecasts(batches, 1, 5, on_primary, auxiliary=(aux, on_aux)))
            self.assertEqual(call.call_count, len(batches))
        self.assertEqual(src.reads, model.plan.layers)
        self.assertEqual(len(order), 2*len(model.plan.layers))
        np.testing.assert_array_equal(got, expected)
        with self.assertRaises(ValueError):
            list(model.forecasts(batches, auxiliary=(aux, None)))

    def test_padded_compact_and_generation_use_same_head(self):
        cfg = small()
        src = Tiny(cfg)
        ids = np.arange(12).reshape(2, 6)
        with TemporaryDirectory() as tmp:
            slim, wide = _plans(cfg, Path(tmp))
            compact = Model(src, slim, None)
            padded = execute(compact, "padded")
            self.assertIs(execute(compact, "fold"), compact)
            with patch.object(engine, "readout", wraps=readout) as call:
                np.testing.assert_array_equal(padded.predict(ids), Model(src, wide, None).predict(ids))
                self.assertEqual(call.call_count, 2)
                tapes.sample(compact, ids, 180, lambda ids: None, steps=2)
                tapes.greedy(padded, ids, steps=3)
                self.assertEqual(call.call_count, 7)
            with self.assertRaises(ValueError):
                execute(Original(src, slim, None), "fold")


def parity(device="cpu"):
    """Use real BF16 tensors to check precision, frozen states and compact reload."""
    import torch

    with torch.inference_mode(), TemporaryDirectory() as tmp:
        # The last row straddles a tile boundary. BF16 would round the sum to 1.
        x = torch.ones((1, 2), dtype=torch.bfloat16, device=device)
        w = torch.ones((TILE + 1, 2), dtype=torch.bfloat16, device=device)
        w[-1, 1] = 2.**-9
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            tiled = readout(x, w)
        if tiled.dtype != np.float32 or tiled[0, -1] != 1 + 2.**-9:
            raise AssertionError("rounded the vocabulary product before reading")
        if (x @ w.T)[0, -1].item() != 1.:
            raise AssertionError("fixture lost BF16 sensitivity")

        cfg = small(32, 8, 64)
        src = Tiny(cfg)
        src.w = {k: torch.as_tensor(v, device=device, dtype=torch.bfloat16)
                 for k, v in src.w.items()}
        ids = np.arange(24).reshape(4, 6)
        full = Plan(cfg)
        root = Path(tmp)
        slim, wide = _plans(cfg, root)
        # Capture the unmodified decoder's final BF16 states independently.
        for plan in (full, slim, wide):
            outputs = []

            def observe(i, w, x, y, heads, neurons):
                if i == plan.layers[-1]:
                    outputs.append(y)

            low, = Original(src, plan, device).forecasts([ids], 1, 4, observe)
            y = _norm(outputs[0][:, 1:5], src.w[FINAL], cfg["rms_norm_eps"])
            expected = (y.float().reshape(-1, y.shape[-1]) @ src.w[READ].float().T).cpu().numpy()
            result = Model(src, plan, device).predict(ids, 1, 4)
            np.testing.assert_allclose(result, expected, rtol=0, atol=2e-5)
            if np.array_equal(result, low) or src.w[READ].dtype != torch.bfloat16:
                raise AssertionError("incorrect vocabulary precision")

        compact = Model(src, slim, device)
        path = root / "compact"
        compact.materialize(path)
        resident = Model(path, slim, device).load()
        if resident.resident["read"][READ].dtype != torch.bfloat16:
            raise AssertionError("expanded persistent head")
        np.testing.assert_array_equal(compact.predict(ids), resident.predict(ids))
        np.testing.assert_array_equal(execute(resident, "padded").predict(ids),
                                      Model(src, wide, device).predict(ids))


@unittest.skipUnless(find_spec("torch"), "requires installed PyTorch")
class TorchReadout(unittest.TestCase):
    def test_bf16_storage_and_fp32_logits(self):
        parity()
