"""Check held-back activation errors independently of discovery and selection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ..qwen177.engine import Model, block
from ..qwen177.search import _energy
from ..qwen177.structure import DOWN, GATE, O, UP, Edit, Plan
from ..qwen177.test_engine import Tiny, small
from ..qwen178.fold import RIDGE
from .fit import fit
from .fold import Builder, span_summary
from .validate import Transfer, validate


class ConfirmationTests(unittest.TestCase):
    def test_exact_discovery_twin_reverses_on_new_inputs(self):
        # A gated MLP with a common gate and opposite up weights on axis 1.
        # Discovery only exercises axis 0. Confirmation exercises axis 1.
        cfg = small(m=2)
        p = Plan(cfg)
        w = Tiny(cfg).layer(0)
        w[O].fill(0.)
        w[GATE].fill(0.)
        w[GATE][:, :2] = 1.
        w[UP].fill(0.)
        w[UP][:, :2] = [[1., 1.], [1., -1.]]
        w[DOWN][:] = [1., 2.]
        inputs = np.zeros((2, 5, p.width), np.float32)
        inputs[0, :, 0] = inputs[1, :, 1] = 1.
        inputs[:, :, 2] = np.arange(5)
        seen = []
        original = block(p, 0, w, inputs, lambda *args: seen.append(args[-1]))
        x, y = seen[0]
        np.testing.assert_array_equal(x[:, 0], x[:, 1])
        np.testing.assert_array_equal(y[:, 0], -y[:, 1])
        energy = _energy(w[DOWN], x)
        order = np.argsort(energy)
        bank, discovery = fit(x, w[DOWN], energy, order, [1])
        self.assertEqual(discovery["1"]["exact_donors"], 1)
        row = validate(x, y, w[DOWN], energy, order, bank)["1"]
        for which in ("pinned", "current", "all"):
            self.assertLess(discovery["1"][which + "_residual"], 1e-12)
            self.assertLess(row["confirm_" + which + "_residual"], 1e-12)
            self.assertAlmostEqual(row["transfer_" + which], 1 + 1/(1+RIDGE), places=12)
        self.assertAlmostEqual(row["stored_transfer"], 2.)
        self.assertEqual(row["zero_confirm_target"], 0)
        # Run the physical edit through the same layer. Only discovery agrees.
        plan = Plan(cfg, [Edit("neuron", 0, 0)])
        compact = plan.layer(0, w)
        compact[DOWN] = bank[1][1]
        edited = block(plan, 0, compact, inputs)
        np.testing.assert_allclose(edited[0], original[0], atol=1e-5, rtol=0)
        self.assertGreater(np.abs(edited[1] - original[1]).max(), 1.)

    def test_dual_matches_direct_augmented_least_squares(self):
        rng = np.random.default_rng(179)
        x = rng.normal(size=(9, 31)).astype(np.float32)
        y = rng.normal(size=(7, 31)).astype(np.float32)
        x[0] = x[1]
        x[:, 1] = 0  # Active in confirmation but silent in discovery.
        x[:, 3] = -4*x[:, 2]
        order = rng.permutation(x.shape[1])
        model = Transfer(x, y, order)
        for k in (30, 26, 19, 19, 12, 1):
            target = rng.normal(size=(len(x), 4))
            ids = order[k:]
            a = x[:, ids].astype(float)
            lengths = np.linalg.norm(a, axis=0)
            lengths[lengths == 0] = 1.
            augmented = np.vstack((a, np.diag(lengths * np.sqrt(RIDGE))))
            labels = np.vstack((target, np.zeros((len(ids), target.shape[1]))))
            coef = np.linalg.lstsq(augmented, labels, rcond=None)[0]
            expected = y[:, ids] @ coef
            for predicted in (model.selected(ids, target), model.all_survivors(k, target)):
                np.testing.assert_allclose(predicted, expected, atol=1e-11, rtol=0)
        np.testing.assert_array_equal(model.selected([], target), np.zeros((7, 4)))
        with self.assertRaises(ValueError):
            model.all_survivors(2, target)

    def test_zero_confirmation_target_reports_absolute_error(self):
        x = np.array([[1, 1], [0, 0]], np.float32)
        y = np.array([[0, 3], [0, 4]], np.float32)
        w = np.array([[2, 3]], np.float32)
        order, energy = np.arange(2), _energy(w, x)
        bank, _ = fit(x, w, energy, order, [1])
        row = validate(x, y, w, energy, order, bank)["1"]
        self.assertEqual(row["zero_confirm_target"], 1)
        self.assertEqual(row["stored_transfer"], 10.)
        for which in ("pinned", "current", "all"):
            self.assertEqual(row["confirm_" + which + "_residual"], 0.)
            self.assertAlmostEqual(row["transfer_" + which], 10/(1+RIDGE))
        silent = validate(x, y*0, w, energy, order, bank)["1"]
        self.assertEqual(silent["zero_confirm_target"], 1)
        self.assertEqual(silent["stored_transfer"], 0.)

    def test_absolute_and_relative_errors_are_separate(self):
        def layer(zero, error):
            return {"1": dict(zero_confirm_target=zero, exact_donors=0, silent_donors=0,
                              exact_partners=0, transfer_all=error, stored_transfer=error)}
        data = {"diagnostics": [layer(0, .5), layer(1, 8.)]}
        a, b = span_summary(data, [(1, 1), (2, 1)])
        for name in ("transfer_all", "stored_transfer"):
            self.assertIsNone(a[name + "_mean"])
            self.assertEqual(b[name + "_mean"], .5)
            self.assertEqual(b[name + "_max"], .5)
            self.assertEqual(b[name + "_zero_absolute_max"], 8.)

    def test_changing_confirmation_leaves_every_bank_byte_unchanged(self):
        cfg = small()
        model = Model(Tiny(cfg), Plan(cfg), None)
        ids = np.random.default_rng(179).integers(cfg["vocab_size"], size=(5, 8))
        steps = [(1, 1), (2, 4), (3, 8)]

        def build(root, confirm):
            root.mkdir()
            observer = Builder(cfg, 3, root, lambda _: None, steps=steps, confirm=confirm)
            list(model.forecasts([ids], 0, 8, observer))
            files = {p.name: p.read_bytes() for p in root.glob("*.npz")}
            self.assertEqual(len(files), cfg["num_hidden_layers"])
            return observer.finish(), files

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, original = build(root / "discovery", False)
            first, files = build(root / "first", True)
            ids[3:] = (ids[3:] + 1) % cfg["vocab_size"]
            second, changed = build(root / "second", True)
            self.assertEqual(original, files)
            self.assertEqual(files, changed)
            for key in ("files", "probes"):
                self.assertEqual(first[key], second[key])
                self.assertEqual(base[key], first[key])
            for a, b, c in zip(*(span_summary(v, steps) for v in (base, first, second))):
                self.assertNotEqual(b["stored_transfer_mean"], c["stored_transfer_mean"])
                self.assertIn("zero_confirm_target", b)
                for name, value in a.items():
                    self.assertEqual(value, b[name])
                    self.assertEqual(value, c[name])
