"""Exercise the real BF16 write, control, padding and reload on a tiny Qwen3."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ..qwen177.engine import Model
from ..qwen177.structure import DOWN, O, Plan
from ..qwen177.test_engine import Tiny, small
from ..qwen178.layout import Padded
from .fold import Builder, FoldPlan


def _check_columns(src, plans, layer):
    """Independently apply the cut's recorded corrections in original coordinates."""
    import torch
    plan = plans["fold"]
    key = DOWN if plan.kind == "mlp" else O
    weights = src.layer(layer)
    original = weights[key]
    with np.load(plan.directory / f"{layer}.npz", allow_pickle=False) as bank:
        if key == DOWN:
            drop = bank["order"][:plan.cut]
            read = bank[f"mlp_{plan.cut}"]
            anchors = bank[f"mlp_anchors_{plan.cut}"].tolist()
        else:
            width = plan.d * (plan.group if plan.kind == "kv" else 1)
            drop = plan.probe.drop * width + np.arange(width)
            read = bank[plan.kind + "_read"]
            anchors = bank[plan.kind + "_anchors"].tolist()
    keep = np.delete(np.arange(original.shape[1]), drop).tolist()
    if len(set(anchors)) != len(anchors) or not set(anchors).issubset(keep):
        raise AssertionError("invalid surviving columns")
    masked = original.clone()
    masked[:, drop.tolist()] = 0
    wide = masked.clone()
    wide[:, anchors] = torch.as_tensor(read, device=original.device, dtype=torch.bfloat16)
    changes = int((wide != masked).sum())
    for mode, expected in (("wide_fold", wide), ("mask", masked),
                           ("fold", wide[:, keep]), ("delete", masked[:, keep])):
        p = plans[mode]
        before = p.patched, p.changed
        actual = p.layer(layer, weights)[key]
        if actual.dtype != torch.bfloat16 or not torch.equal(actual, expected):
            raise AssertionError("incorrect BF16 read matrix in " + mode)
        counts = (read.size, changes) if mode in ("fold", "wide_fold") else (0, 0)
        if (p.patched-before[0], p.changed-before[1]) != counts:
            raise AssertionError("incorrect BF16 correction counts")


def parity(device="cpu"):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(179)
    cfg = small(128, 32, 256)
    p = Plan(cfg)
    config = Qwen3Config(**cfg, attn_implementation="eager")
    with TemporaryDirectory() as tmp, torch.inference_mode():
        root = Path(tmp)
        hf = Qwen3ForCausalLM(config).to(device=device, dtype=torch.bfloat16).eval()
        ids = torch.arange(32, device=device).view(4, 8)
        src = Tiny(cfg, hf.state_dict())
        src32 = Tiny(cfg, {k: v.float() for k, v in src.w.items()})
        builder = Builder(cfg, 2, root, lambda _: None, steps=[(1, 1), (2, 33)], confirm=True)
        full = Model(src, p, device)
        base, = full.forecasts([ids], 0, 8, builder)
        bank = builder.finish()
        expected = hf(ids, use_cache=False).logits.float().cpu().numpy().reshape(-1, 41)
        np.testing.assert_allclose(base, expected, atol=.01, rtol=0)
        for kind, suffix, cut, saved in (
                ("mlp", 1, 1, 6 * p.width),
                ("mlp", 2, 33, 6 * p.width * 2 * 33),
                ("head", 0, 0, 4 * p.width * p.d),
                ("kv", 0, 0, 4 * p.width * p.d * (p.group + 1))):
            plans = {mode: FoldPlan(cfg, root, bank, suffix, cut, kind, mode)
                     for mode in ("fold", "wide_fold", "mask", "delete")}
            folded = plans["fold"]
            for i in (p.layers[-suffix:] if suffix else [folded.probe.layer]):
                _check_columns(src, plans, i)
            if not folded.changed:
                raise AssertionError("no BF16 correction survived on random fixture")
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
                    path = root / f"{kind}-{cut}"
                    model.materialize(path)
                    model = Model(path, plan, device).load()
                    np.testing.assert_array_equal(model.predict(ids, 0, 8), pred)
                if kind == "mlp" and not plan.wide:
                    padded = Padded(model)
                    if padded.index_bytes != suffix * ((p.m + 7)//8):
                        raise AssertionError("incorrect mapping cost")
                    wide = Model(src, plans["wide_fold" if mode == "fold" else "mask"], device)
                    np.testing.assert_array_equal(padded.predict(ids, 0, 8), wide.predict(ids, 0, 8))
                logits32[mode] = Model(src32, plan, device).predict(ids, 0, 8)
            for compact, wide in (("fold", "wide_fold"), ("delete", "mask")):
                np.testing.assert_allclose(logits32[compact], logits32[wide], atol=2e-5, rtol=0)
        np.testing.assert_array_equal(full.predict(ids, 0, 8), base)


@unittest.skipUnless(find_spec("torch"), "requires installed Torch")
class TorchTests(unittest.TestCase):
    def test_fold_and_reload(self):
        parity()
