"""Local CPU preflight and GPU smoke on fresh in-memory Qwen3 weights."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from binary.world.qwen177.engine import Model
from binary.world.qwen177.structure import DOWN, O, Plan
from binary.world.qwen177.test_engine import Tiny, small
from binary.world.qwen178.fold import Builder, FoldPlan
from binary.world.qwen178.layout import Padded


def _check_columns(src, plans, layer):
    """Check actual BF16 anchor writes, compact order and the two controls."""
    import torch
    plan = plans["fold"]
    key = DOWN if plan.kind == "mlp" else O
    w = src.layer(layer)
    original = w[key]
    with np.load(plan.directory / f"{layer}.npz", allow_pickle=False) as bank:
        if key == DOWN:
            drop = bank["order"][:plan.cut]
            read = bank[f"mlp_{plan.cut}"]
        else:
            width = plan.d * (plan.group if plan.kind == "kv" else 1)
            drop = plan.probe.drop * width + np.arange(width)
            read = bank[plan.kind + "_read"]
        anchors = bank[plan.kind + "_anchors"].tolist()
    keep = np.delete(np.arange(original.shape[1]), drop).tolist()
    masked = original.clone()
    masked[:, drop.tolist()] = 0
    wide = masked.clone()
    wide[:, anchors] = torch.as_tensor(read, device=original.device, dtype=torch.bfloat16)
    if torch.equal(wide, masked):
        raise AssertionError("all corrections vanished at BF16")
    for mode, expected in (("wide_fold", wide), ("mask", masked),
                           ("fold", wide[:, keep]), ("delete", masked[:, keep])):
        actual = plans[mode].layer(layer, w)[key]
        if actual.dtype != torch.bfloat16 or not torch.equal(actual, expected):
            raise AssertionError("incorrect BF16 read matrix in " + mode)


def parity(device="cpu"):
    """Check compressed and wide paths, without a tokenizer, network or real data."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(178)
    cfg = small(128, 32, 256)
    p = Plan(cfg)
    config = Qwen3Config(**cfg, attn_implementation="eager")
    with TemporaryDirectory() as tmp, torch.inference_mode():
        root = Path(tmp)
        hf = Qwen3ForCausalLM(config).to(device=device, dtype=torch.bfloat16).eval()
        ids = torch.arange(32, device=device).view(4, 8)
        src = Tiny(cfg, hf.state_dict())
        src32 = Tiny(cfg, {k: v.float() for k, v in src.w.items()})
        builder = Builder(cfg, 2, root, lambda _: None, steps=[(1, 1), (2, 33)])
        full = Model(src, p, device)
        base, = full.forecasts([ids], 0, 8, builder)
        bank = builder.finish()
        expected = hf(ids, use_cache=False).logits.float().cpu().numpy().reshape(-1, 41)
        np.testing.assert_allclose(base, expected, atol=.01, rtol=0)
        for kind, suffix, cut, saved in (
                ("mlp", 2, 33, 6 * p.width * 2 * 33),
                ("head", 0, 0, 4 * p.width * p.d),
                ("kv", 0, 0, 4 * p.width * p.d * (p.group + 1))):
            plans = {mode: FoldPlan(cfg, root, bank, suffix, cut, kind, mode)
                     for mode in ("fold", "wide_fold", "mask", "delete")}
            folded = plans["fold"]
            layers = p.layers[-suffix:] if suffix else [folded.probe.layer]
            for i in layers:
                _check_columns(src, plans, i)
            logits32 = {}
            for mode, plan in plans.items():
                model = Model(src, plan, device)
                size = sum(v.nbytes for _, w in model.parts() for v in w.values())
                if size != plan.nbytes or size != p.nbytes - (0 if plan.wide else saved):
                    raise AssertionError("physical storage mismatch")
                pred = model.predict(ids, 0, 8)
                if pred.shape != base.shape or not np.isfinite(pred).all():
                    raise AssertionError("invalid forecast")
                if mode == "fold":
                    model.materialize(root / kind)
                    loaded = Model(root / kind, plan, device).load()
                    np.testing.assert_array_equal(loaded.predict(ids, 0, 8), pred)
                    if kind == "mlp":
                        padded = Padded(loaded)
                        if padded.index_bytes != 2 * 256 // 8:
                            raise AssertionError("incorrect mapping cost")
                        wide = Model(src, plans["wide_fold"], device)
                        np.testing.assert_array_equal(padded.predict(ids, 0, 8), wide.predict(ids, 0, 8))
                logits32[mode] = Model(src32, plan, device).predict(ids, 0, 8)
            for compact, wide in (("fold", "wide_fold"), ("delete", "mask")):
                np.testing.assert_allclose(logits32[compact], logits32[wide], atol=2e-5, rtol=0)
        np.testing.assert_array_equal(full.predict(ids, 0, 8), base)


@unittest.skipUnless(find_spec("torch"), "requires installed Torch")
class TorchTests(unittest.TestCase):
    def test_fold_and_reload(self):
        parity()
