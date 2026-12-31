import json
import unittest

import numpy as np

from ..qwen178.gate import Gate as LayoutGate
from .gate import Gate, _neighbours, _rounding


class ReadoutTests(unittest.TestCase):
    def test_all_finite_bf16_neighbours(self):
        # Independent oracle from the full finite bit-pattern table.
        bits = np.arange(65536, dtype=np.uint32) << 16
        values = bits.view(np.float32)
        z = np.unique(values[np.isfinite(values)]).astype(np.float64)
        lower, higher = _neighbours(z)
        np.testing.assert_array_equal(lower, np.r_[z[0], z[:-1]])
        np.testing.assert_array_equal(higher, np.r_[z[1:], z[-1]])

    def test_subnormal_and_saturation(self):
        tiny = 2.**-133
        largest = 255. * 2**120
        x = np.array([[0., 0.], [largest, largest], [largest, -largest],
                      [-largest, -largest]])
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            radius = _rounding(x)
            self.assertEqual(radius.tolist(), [tiny/4, .5, 0., .5])
            self.assertEqual(_rounding(x[:, :1]).tolist(), [0.] * 4)

    def test_matches_independent_softmax(self):
        rng = np.random.default_rng(179)
        x = rng.integers(-40, 41, size=(19, 27)).astype(np.float32) / 4
        original = x.copy()

        def probs(z):
            a = np.exp(z.astype(np.float64))
            return a / a.sum()

        radii = []
        for row in x:
            p = probs(row)
            largest = 0.
            for j in np.argsort(row)[-8:]:
                for value in _neighbours(row[j:j+1].astype(np.float64)):
                    y = row.copy()
                    y[j] = value[0]
                    largest = max(largest, .5*np.abs(probs(y)-p).sum())
            radii.append(largest)
        np.testing.assert_allclose(_rounding(x), radii, rtol=0., atol=2e-15)
        np.testing.assert_array_equal(x, original)

    def test_top_eight_only(self):
        # All eight leaders have the subnormal step. The ninth token
        # has a very different resolution and must not set this radius.
        base = np.array([[0.] * 8 + [-1.]])
        self.assertLess(_rounding(base)[0], 1e-39)
        self.assertGreater(_rounding(base[:, 1:])[0], 1e-5)


class GateTests(unittest.TestCase):
    def test_distributions_are_over_sites_and_use_the_sitewise_maximum(self):
        x = np.array([[32., 32.], [16., 16.], [8., 8.], [4., 4.], [2., 2.]])
        other = x.copy()
        other[:, 0] += [0., 0., .125, .25, .5]
        summary = Gate(x, [x]*15 + [other]).summary()
        layout = 1/(1+np.exp(x[:, 0]-other[:, 0])) - .5
        rounding = 1/(1+np.exp(-x[:, 0]/128)) - .5
        for key, expected in (("strict_tv_limit", layout), ("rounding_tv", rounding),
                              ("tv_limit", np.maximum(layout, rounding))):
            names = ("min", "median", "p90", "p99", "max")
            actual = [summary[key + "_" + name] for name in names]
            np.testing.assert_allclose(actual, np.percentile(expected, [0, 50, 90, 99, 100]),
                                       rtol=0., atol=2e-15)
            self.assertAlmostEqual(summary[key + "_mean"], float(expected.mean()))

    def test_one_step_rescue_per_site_and_strict_comparison(self):
        base = np.array([[16., 16.], [16., 16.], [1., 1.], [16., 16.]])
        other = np.array([[16.125, 16.], [16.25, 16.], [1.125, 1.], [16., 16.125]])
        gate = Gate(base, [base]*16)
        strict = LayoutGate(base, [base]*16)
        labels = [0]*4
        stats, failed = gate.audit(other, labels)
        old, _ = strict.audit(other, labels)
        json.dumps([gate.summary(), stats], allow_nan=False)
        for key, value in old.items():
            strict_key = "strict_" + key if key in ("tv_vetoes", "max_excess_tv") else key
            self.assertEqual(stats[strict_key], value)
        self.assertEqual(failed.tolist(), [False, True, True, True])
        self.assertEqual(stats["unseen_winners"], 1)
        self.assertEqual(stats["rounding_rescues"], 1)
        self.assertEqual(stats["strict_tv_vetoes"], 4)
        self.assertEqual(stats["tv_vetoes"], 3)
        self.assertEqual(stats["strict_tv_vetoes"], stats["tv_vetoes"]+stats["rounding_rescues"])
        self.assertLess(stats["max_excess_tv"], stats["strict_max_excess_tv"])
        summary = gate.summary()
        self.assertEqual(summary["rounding_raised_limits"], 4)
        self.assertEqual(summary["strict_tv_zero_limits"], 4)
        self.assertEqual(summary["tv_zero_limits"], 0)
        self.assertAlmostEqual(summary["tv_limit_max"], 1/(1+np.exp(-.125))-.5)

    def test_layout_wins_if_larger_and_unseen_still_fails(self):
        base = np.array([[16., 16., 16.], [16., 16., 16.]])
        repeat = np.array([[16., 17., 16.], [16., 16., 16.]])
        gate = Gate(base, [base]*15 + [repeat])
        labels = [0, 1]
        stats, veto = gate.audit(repeat, labels)
        self.assertEqual(veto.tolist(), [False, False])
        self.assertEqual(stats["rounding_rescues"], 0)
        self.assertEqual(stats["unseen_winners"], 0)
        self.assertEqual(gate.summary()["tv_limit_max"], stats["tv_max"])
        self.assertEqual(gate.summary()["rounding_raised_limits"], 1)
        changed = np.array([[16., 16., 16.125], [16., 16.125, 16.]])
        stats, veto = gate.audit(changed, labels)
        self.assertEqual(stats["unseen_winners"], 2)
        self.assertEqual(veto.tolist(), [True, True])
        self.assertEqual(stats["max_excess_tv"], 0.)
        self.assertEqual(stats["rounding_rescues"], 0)

    def test_one_step_boundaries_across_chunks(self):
        x = np.random.default_rng(179).integers(-128, 128, (17, 31)).astype(np.float32) / 4
        gate = Gate(x, iter([x]*16))
        frozen = gate.summary()
        for j in np.argsort(x, axis=1)[:, -8:].T:
            r = np.arange(len(x))
            for value in _neighbours(x[r, j].astype(np.float64)):
                y = x.copy()
                y[r, j] = value
                stats, veto = gate.audit(y, j)
                self.assertEqual(stats["max_excess_tv"], 0.)
                np.testing.assert_array_equal(veto, x.argmax(1) != y.argmax(1))
        self.assertEqual(gate.summary(), frozen)

    def test_bad_precision_and_invalid_inputs(self):
        x = np.array([[1., 0.]])
        gate = Gate(x, [x]*16)
        for value in (.1, 1+2.**-40, 2.**-134, 2.**130, np.inf, np.nan):
            invalid = np.array([[1., value]])
            with self.assertRaises(ValueError):
                Gate(invalid, [x]*16)
            with self.assertRaises(ValueError):
                Gate(x, [x]*15 + [invalid])
            with self.assertRaises(ValueError):
                gate.audit(invalid, [0])
        for seq in ([x]*15, [x]*17, [x[:, :1]]*16):
            with self.assertRaises(ValueError):
                Gate(x, seq)
        with self.assertRaises(ValueError):
            gate.audit(x, [2])
