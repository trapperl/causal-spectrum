"""Independent FP32 resolution, winner, layout and split checks."""
import json
import unittest

import numpy as np

from ..qwen178.gate import Gate as LayoutGate
from .gate import Gate, _neighbours, _rounding, split_metrics


class ReadoutTests(unittest.TestCase):
    def test_fp32_neighbors_and_boundaries(self):
        tiny = 2.**-149
        largest = float(np.finfo(np.float32).max)
        x = np.array([0., -0., tiny, -tiny, 16., -16., largest, -largest], np.float32)
        lower, upper = _neighbours(x)
        np.testing.assert_array_equal(lower, [-tiny, -tiny, 0., -2*tiny, 16.-2.**-20,
                                              -16.-2.**-19, largest-2.**104, -largest])
        np.testing.assert_array_equal(upper, [tiny, tiny, 2*tiny, 0., 16.+2.**-19,
                                              -16.+2.**-20, largest, -largest+2.**104])

    def test_extremes_and_singleton(self):
        maximum = np.finfo(np.float32).max
        x = np.array([[0., 0.], [maximum, maximum], [maximum, -maximum],
                      [-maximum, -maximum]], np.float32)
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            self.assertEqual(_rounding(x).tolist(), [2.**-151, .5, 0., .5])
            self.assertEqual(_rounding(x[:, :1]).tolist(), [0.] * 4)

    def test_independent_softmax_and_top_eight(self):
        x = np.random.default_rng(180).uniform(-9., 9., (23, 21)).astype(np.float32)
        saved = x.copy()

        def prob(row):
            a = np.exp(row.astype(float))
            return a / a.sum()

        expected = []
        for row in x:
            p = prob(row)
            distances = []
            for j in np.argsort(-row, kind="stable")[:8]:
                for step in (-1, 1):
                    # Bit-pattern oracle on finite normal logits.
                    other = row.copy()
                    other.view(np.uint32)[j] = int(row.view(np.uint32)[j])+step
                    distances.append(.5*np.abs(p-prob(other)).sum())
            expected.append(max(distances))
        np.testing.assert_allclose(_rounding(x), expected, atol=2e-15, rtol=0.)
        np.testing.assert_array_equal(x, saved)
        tied = np.array([[0.] * 8 + [-1.]], np.float32)
        self.assertLess(_rounding(tied)[0], 1e-44)
        self.assertGreater(_rounding(tied[:, 1:])[0], 1e-10)


class GateTests(unittest.TestCase):
    def test_same_winner_one_step_and_strict_vetoes(self):
        base = np.full((4, 2), 16., np.float32)
        trial = base.copy()
        trial[0, 0] += 2.**-19
        trial[1, 0] += 2.**-18
        trial[2, 0] += .125  # A BF16 step must not set this allowance.
        trial[3, 1] += 2.**-19  # New winner even though the TV is within range.
        gate = Gate(base, [base]*16)
        labels = [0]*4
        stats, veto = gate.audit(trial, labels)
        strict, _ = LayoutGate(base, [base]*16).audit(trial, labels)
        json.dumps([gate.summary(), stats], allow_nan=False)
        for key, value in strict.items():
            alias = "strict_" + key if key in ("tv_vetoes", "max_excess_tv") else key
            self.assertEqual(stats[alias], value)
        self.assertEqual(veto.tolist(), [False, True, True, True])
        self.assertEqual(stats["unseen_winners"], 1)
        self.assertEqual(stats["rounding_rescues"], 1)
        self.assertEqual(stats["strict_tv_vetoes"], 4)
        self.assertEqual(stats["tv_vetoes"], 3)
        self.assertEqual(gate.summary()["strict_tv_zero_limits"], 4)
        self.assertEqual(gate.summary()["tv_zero_limits"], 0)
        self.assertAlmostEqual(gate.summary()["tv_limit_max"], .5*np.tanh(2.**-20), places=14)

    def test_full_precision_one_step_replay(self):
        x = np.random.default_rng(180).uniform(-10, 10, (19, 31)).astype(np.float32)
        x[0, :] = 1.
        x[1, :] = -2.
        gate = Gate(x, iter([x]*16))
        snapshot = gate.summary()
        rows = np.arange(len(x))
        for j in np.argsort(-x, axis=1, kind="stable")[:, :8].T:
            for value in _neighbours(x[rows, j]):
                y = x.copy()
                y[rows, j] = value
                stats, veto = gate.audit(y, j)
                self.assertEqual(stats["max_excess_tv"], 0.)
                np.testing.assert_array_equal(veto, x.argmax(1) != y.argmax(1))
        self.assertEqual(gate.summary(), snapshot)

    def test_layout_dominance_and_allowance_distributions(self):
        x = np.array([[32., 32.], [16., 16.], [8., 8.], [4., 4.], [2., 2.]], np.float32)
        repeat = x.copy()
        repeat[:, 1] += [0., 0., .125, .25, .5]
        gate = Gate(x, [x]*15 + [repeat])
        stats, veto = gate.audit(repeat, [0]*5)
        self.assertFalse(veto.any())
        self.assertEqual(stats["unseen_winners"], 0)
        self.assertEqual(stats["top1_changes"], 3)
        summary = gate.summary()
        self.assertEqual(summary["rounding_raised_limits"], 2)
        strict = .5*np.tanh((repeat[:, 1] - x[:, 1]).astype(float)/2)
        rounding = .5*np.tanh(x[:, 0].astype(float)*2.**-24)
        for key, expected in (("strict_tv_limit", strict), ("rounding_tv", rounding),
                              ("tv_limit", np.maximum(strict, rounding))):
            names = ("min", "median", "p90", "p99", "max")
            actual = [summary[key + "_" + name] for name in names]
            np.testing.assert_allclose(actual, np.percentile(expected, [0, 50, 90, 99, 100]),
                                       rtol=0., atol=2e-15)
            self.assertAlmostEqual(summary[key + "_mean"], float(expected.mean()), places=14)

    def test_invalid_readouts(self):
        x = np.array([[1., .1]], np.float32)
        gate = Gate(x, [x]*16)
        for bad in (x.astype(np.float64), x.astype(np.float16), x[:, 0],
                    np.full_like(x, np.nan), np.full_like(x, np.inf)):
            with self.assertRaises(ValueError):
                Gate(bad, [x]*16)
            with self.assertRaises(ValueError):
                Gate(x, [x]*15 + [bad])
            with self.assertRaises(ValueError):
                gate.audit(bad, [0])
        for seq in ([x]*15, [x]*17, [x[:, :1]]*16):
            with self.assertRaises(ValueError):
                Gate(x, seq)
        with self.assertRaises(ValueError):
            gate.audit(x, [2])

    def test_split_metrics_preserve_half_order(self):
        base = np.random.default_rng(180).normal(size=(18, 13)).astype(np.float32)
        trial = base.copy()
        trial[9:, 0] += 2.
        labels = np.arange(18) % 13
        data = split_metrics(base, trial, labels)
        json.dumps(data, allow_nan=False)
        self.assertEqual(data["fit_tv_mean"], 0.)
        self.assertEqual(data["fit_kl_mean_nats"], 0.)
        self.assertGreater(data["confirm_tv_mean"], 0.)
        self.assertGreater(data["confirm_kl_mean_nats"], 0.)
        for part, prefix in ((slice(9), "fit_"), (slice(9, None), "confirm_")):
            x = base[part]
            expected, _ = LayoutGate(x, [x]*16).audit(trial[part], labels[part])
            for key in ("tv_mean", "tv_max", "kl_mean_nats", "kl_max_nats", "top1_changes",
                        "top1_agreement", "prefixes", "ppl", "base_ppl"):
                self.assertEqual(data[prefix+key], expected[key])
        for args in ((base[:3], trial[:3], labels[:3]), (base, trial[:3], labels),
                     (base, trial, labels[:3]), (base, trial, labels+13),
                     (base, trial.astype(float), labels)):
            with self.assertRaises(ValueError):
                split_metrics(*args)
