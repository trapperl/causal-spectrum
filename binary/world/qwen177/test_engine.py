"""Synthetic checks. The requested machine must additionally pass the HF tests."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .engine import Model
from .source import CONFIG, TENSOR_BYTES
from .structure import (EMBED, FINAL, READ, PRE, POST, Q, K, V, O, QN, KN,
                        GATE, UP, DOWN, Edit, Plan)


def small(h=12, d=4, m=18):
    return dict(hidden_size=h, head_dim=d, intermediate_size=m, num_hidden_layers=3,
                num_attention_heads=4, num_key_value_heads=2, vocab_size=41,
                rope_theta=1000000., rms_norm_eps=1e-6)


class Tiny:
    def __init__(self, config, state=None):
        self.config = config
        self.reads = []
        if state is not None:
            self.w = state
            return
        p = Plan(config)
        h, d, m, vocab = p.width, p.d, p.m, config["vocab_size"]
        rng = np.random.default_rng(177)
        def rand(*shape):
            return (rng.standard_normal(shape) * .15).astype(np.float32)
        self.w = {EMBED: rand(vocab, h), FINAL: 1 + rand(h), READ: rand(vocab, h)}
        for i in p.layers:
            self.w.update({f"model.layers.{i}.{key}": arr for key, arr in {
                PRE: 1+rand(h), POST: 1+rand(h), QN: 1+rand(d), KN: 1+rand(d),
                Q: rand(p.q*d, h), K: rand(p.k*d, h), V: rand(p.k*d, h),
                O: rand(h, p.q*d), GATE: rand(m, h), UP: rand(m, h), DOWN: rand(h, m)
            }.items()})

    def layer(self, i, device=None):
        self.reads.append(i)
        prefix = f"model.layers.{i}."
        return {k[len(prefix):]: v for k, v in self.w.items() if k.startswith(prefix)}

    def get(self, key, device=None):
        return self.w[key]


class Engine(unittest.TestCase):
    def setUp(self):
        self.cfg = small()
        self.src = Tiny(self.cfg)
        self.base = Plan(self.cfg)
        self.ids = np.array([[1, 3, 8, 13], [3, 9, 0, 1]])

    def test_full_size(self):
        self.assertEqual(Plan(CONFIG).nbytes, TENSOR_BYTES)
        self.assertEqual(TENSOR_BYTES - Plan(CONFIG, [Edit("neuron", 0, 0)]).nbytes, 30720)

    def test_all_slices_and_original_untouched(self):
        edits = [Edit("head", 0, 1), Edit("kv", 1, 1), Edit("neuron", 0, 2),
                 Edit("layer", 2), Edit("residual", drop=6, keep=4)]
        original = {k: w.copy() for k, w in self.src.w.items()}
        prev = self.base.nbytes
        for n in range(1, len(edits)+1):
            p = Plan(self.cfg, edits[:n])
            model = Model(self.src, p, None)
            self.assertLess(p.nbytes, prev)
            prev = p.nbytes
            size = sum(w.size for _, part in model.parts() for w in part.values())
            self.assertEqual(size*2, p.nbytes)
            self.assertEqual(model.predict(self.ids).shape, (2, 41))
        self.assertEqual(p.routing, {0: [0, 1, 1], 1: [0, 0]})
        self.assertEqual(p.width, 11)
        for k in original:
            np.testing.assert_array_equal(original[k], self.src.w[k])

    def test_null_and_non_null(self):
        w = self.src.layer(0)
        w[DOWN][:, 3] = 0
        w[O][:, 4:8] = 0
        full = Model(self.src, self.base, None).predict(self.ids)
        plan = Plan(self.cfg, [Edit("head", 0, 1), Edit("neuron", 0, 3)])
        np.testing.assert_allclose(Model(self.src, plan, None).predict(self.ids), full, atol=2e-6)
        plan = Plan(self.cfg, [Edit("kv", 0, 0)])
        self.assertGreater(abs(Model(self.src, plan, None).predict(self.ids) - full).max(), .01)

    def test_fold_duplicates(self):
        self.src.w[EMBED][:, 2] = self.src.w[EMBED][:, 8]
        for i in self.base.layers:
            w = self.src.layer(i)
            for key in (O, DOWN):
                w[key][2] = w[key][8]
            w[PRE][8] = 0
        folded = Plan(self.cfg, [Edit("residual", drop=2, keep=8)])
        np.testing.assert_allclose(Model(self.src, folded, None).predict(self.ids),
                                   Model(self.src, self.base, None).predict(self.ids), atol=3e-6)

    def test_causal_layouts_share_one_pass(self):
        model = Model(self.src, self.base, None)
        a, b = model.forecasts([self.ids, np.pad(self.ids, ((0, 0), (0, 3)))], 0, 4)
        self.assertEqual(self.src.reads, [0, 1, 2])
        np.testing.assert_allclose(a, b, atol=1e-6)
        for i in range(4):
            np.testing.assert_allclose(model.predict(self.ids[:, :i+1]), a[i::4], atol=2e-6)

    def test_refuse_bad_plan(self):
        for edits in ([Edit("kv", 0, 0), Edit("kv", 0, 1)],
                      [Edit("layer", 1), Edit("head", 1, 0)],
                      [Edit("residual", drop=3, keep=1), Edit("residual", drop=1, keep=4)],
                      [Edit("neuron", 0, -1)]):
            with self.assertRaises(ValueError):
                Plan(self.cfg, edits)


def parity(device):
    """Compare against the installed Transformers eager decoder, no Hub calls."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = small(128, 32, 256)
    torch.manual_seed(177)
    config = Qwen3Config(**cfg, attn_implementation="eager")
    with torch.inference_mode():
        hf = Qwen3ForCausalLM(config).to(device).eval()
        ids = torch.tensor([[0, 1, 2, 3], [4, 2, 1, 0]], device=device)
        for dtype, tol in [(torch.float32, 2e-5), (torch.bfloat16, 0.01)]:
            hf.to(dtype=dtype)
            expected = hf(ids, use_cache=False).logits.float().cpu().numpy().reshape(-1, 41)
            src = Tiny(cfg, hf.state_dict())
            actual = Model(src, Plan(cfg), device).predict(ids, 0, 4)
            np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)
        packed = Model(src, Plan(cfg), device).load(rounded=True)
        if not packed.nbytes < Plan(cfg).nbytes or not np.isfinite(packed.predict(ids)).all():
            raise ValueError("packed model check")
        plan = Plan(cfg, [Edit("head", 0, 2), Edit("neuron", 0, 1), Edit("kv", 1, 1),
                          Edit("residual", drop=4, keep=9), Edit("layer", 2)])
        model = Model(src, plan, device)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "slices"
            model.materialize(path)
            loaded = Model(path, plan, device).load()
            np.testing.assert_array_equal(loaded.predict(ids), model.predict(ids))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires job environment")
class TorchEngine(unittest.TestCase):
    def test_installed_transformers_and_reload(self):
        parity("cpu")
