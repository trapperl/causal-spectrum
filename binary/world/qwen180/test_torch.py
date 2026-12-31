"""Small BF16 screening and physical-edit checks for the CPU and GPU preflight."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ..qwen177.structure import DOWN, GATE, UP, Plan
from ..qwen177.test_engine import Tiny, small
from .engine import Model, execute
from .fold import Builder, FoldPlan
from .repair import screen_read


def _rounding(device):
    import torch

    weight = torch.ones((1, 2), dtype=torch.bfloat16, device=device)
    ids = np.array([1])
    original = weight[:, 1:].float().cpu().numpy()
    x = np.arange(1, 9, dtype=np.float32)[:, None]
    # The raw proposal exactly reproduces the target, but all writes round
    # back to the original. Even a perfect real fit must fall back here.
    keep, stats = screen_read(weight, ids, original, original + 2.**-10, x, x * 2.**-10)
    if (len(keep[0]) or keep[1].shape != (1, 0) or stats["fallback"] != 1
            or stats["screen_error"] != 1. or stats["unscaled_error"] != 1.):
        raise AssertionError("credited a correction that vanished in BF16")
    # Halving this proposal is exactly representable and helps every group.
    keep, stats = screen_read(weight, ids, original, original + 1/16, x, x / 32)
    np.testing.assert_array_equal(keep[0], ids)
    np.testing.assert_array_equal(keep[1], [[1 + 1/32]])
    if (stats["scale"] != .5 or stats["improved_groups"] != 4
            or stats["worse_groups"] or stats["screen_error"] != 0.):
        raise AssertionError("wrong post-cast shrinkage choice")


def parity(device="cpu"):
    """Verify a signed twin, partial BF16 write loss, transfer and both layouts."""
    import torch

    with torch.inference_mode(), TemporaryDirectory() as tmp:
        _rounding(device)
        root = Path(tmp)
        cfg = small(h=32, d=8, m=2)
        src = Tiny(cfg)
        src.w = {k: torch.as_tensor(v, dtype=torch.bfloat16, device=device)
                 for k, v in src.w.items()}
        full = Model(src, Plan(cfg), device)
        last = full.plan.layers[-1]
        w = src.layer(last)
        w[GATE][0] = w[GATE][1]
        w[UP][0] = -w[UP][1]
        # Identical gates and opposite up rows give a signed partner. Half
        # the output coordinates are too small to alter the survivor in BF16.
        w[DOWN][:, 1] = 1.
        w[DOWN][::2, 0] = 2.**-10
        w[DOWN][1::2, 0] = .25
        original = w[DOWN].clone()
        expected = (original[:, 1:] - original[:, :1]).to(torch.bfloat16)
        if int((expected != original[:, 1:]).sum()) != full.plan.width//2:
            raise AssertionError("fixture lost BF16 sensitivity")

        ids = np.arange(32).reshape(4, 8)
        extra = np.arange(48*8).reshape(48, 8) % cfg["vocab_size"]
        builder = Builder(cfg, 2, root, lambda _: None, steps=[(1, 1)], confirm=True)
        base, = full.forecasts([ids], 0, 8, builder, auxiliary=(extra, builder.auxiliary))
        bank = builder.finish()
        stats = bank["diagnostics"][-1]["1"]
        if stats["exact_donors"] != 1 or stats["fallback"] or stats["worse_groups"]:
            raise AssertionError("missed signed survivor or selected harmful write")

        # Recompute the confirmation loss directly from the actual two BF16
        # matrices and a separate unedited traversal, independent of the solver.
        confirmation = []

        def capture(i, w, x, y, heads, neurons):
            if i == last:
                confirmation.append(neurons[2:].float().cpu().numpy().reshape(-1, 2))

        repeated, = full.forecasts([ids], 0, 8, capture)
        np.testing.assert_array_equal(base, repeated)
        x = confirmation[0].astype(np.float64)
        np.testing.assert_array_equal(x[:, 0], -x[:, 1])
        b = original.float().cpu().numpy().astype(np.float64)
        lost = x[:, :1] @ b[:, :1].T
        recovered = x[:, 1:] @ (expected.float().cpu().numpy() - b[:, 1:]).T
        error = np.linalg.norm(lost - recovered) / np.linalg.norm(lost)
        if not 0. < error < 1.:
            raise AssertionError("expected only partial recovery")
        np.testing.assert_allclose(stats["transfer_error"], error, rtol=0, atol=1e-10)
        # The same ratio holds on every nonzero batch for this signed pair.
        np.testing.assert_allclose(stats["screen_error"], error, rtol=0, atol=1e-10)

        outputs = {}
        for mode, control in (("fold", "wide_fold"), ("delete", "mask")):
            p = FoldPlan(cfg, root, bank, 1, 1, mode=mode)
            actual = p.layer(last, w)[DOWN]
            correct = mode == "fold"
            wanted = expected if correct else original[:, 1:]
            if actual.dtype != torch.bfloat16 or not torch.equal(actual, wanted):
                raise AssertionError("wrong physical BF16 correction")
            if p.changed != (full.plan.width//2 if correct else 0):
                raise AssertionError("wrong post-cast write count")
            compact = Model(src, p, device)
            padded = execute(compact, "padded")
            wide = Model(src, FoldPlan(cfg, root, bank, 1, 1, mode=control), device)
            outputs[mode] = compact.predict(ids, 0, 8)
            outputs[control] = padded.predict(ids, 0, 8)
            np.testing.assert_array_equal(outputs[control], wide.predict(ids, 0, 8))
        for scores in outputs.values():
            if scores.shape != base.shape or not np.isfinite(scores).all():
                raise AssertionError("invalid compact or padded forecast")
        if np.array_equal(outputs["wide_fold"], outputs["mask"]):
            raise AssertionError("correction had no forecast effect")
        if not torch.equal(w[DOWN], original):
            raise AssertionError("source read modified")

        # A silent donor exercises the entirely empty anchor path on Torch.
        w[GATE][0].zero_()
        sub = root / "fallback"
        sub.mkdir()
        empty = Builder(cfg, 2, sub, lambda _: None, steps=[(1, 1)], confirm=True)
        _, = full.forecasts([ids], 0, 8, empty, auxiliary=(extra, empty.auxiliary))
        frozen = empty.finish()
        if not frozen["diagnostics"][-1]["1"]["fallback"]:
            raise AssertionError("silent donor received spurious credit")
        for layout in ("fold", "padded"):
            plain = FoldPlan(cfg, sub, frozen, 1, 1, mode="delete")
            repair = FoldPlan(cfg, sub, frozen, 1, 1)
            deletion = execute(Model(src, plain, device), layout)
            restored = execute(Model(src, repair, device), layout)
            np.testing.assert_array_equal(deletion.predict(ids), restored.predict(ids))
            if repair.changed or repair.patched:
                raise AssertionError("empty correction wrote weights")


@unittest.skipUnless(find_spec("torch"), "requires installed PyTorch")
class TorchTests(unittest.TestCase):
    def test_screen_and_physical_transfer(self):
        parity()
