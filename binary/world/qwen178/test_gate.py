import json
import unittest

import numpy as np

from binary.world.qwen177.evidence import scores
from binary.world.qwen178.gate import Gate


class GateTests(unittest.TestCase):
    def test_all_layouts_pass_including_new_winners(self):
        base = np.tile(np.array([.2, .1, 0.], np.float32), (11, 1))
        repeat = base.copy()
        repeat[-1] = [0, 1, .1]
        gate = Gate(base, iter([base]*15 + [repeat]))
        labels = np.arange(len(base)) % 3
        summary = gate.summary()
        json.dumps(summary, allow_nan=False)
        self.assertEqual(summary["layout_top1_unstable_prefixes"], 1)
        self.assertEqual(summary["tv_zero_limits"], 10)
        self.assertAlmostEqual(summary["layout_top1_agreement"], 1 - 1/(11*16))
        stats, veto = gate.audit(repeat, labels)
        json.dumps(stats, allow_nan=False)
        for k, v in scores(base, repeat, labels).items():
            self.assertEqual(stats[k], v)
        self.assertAlmostEqual(summary["layout_kl_mean_nats"], stats["kl_mean_nats"]/16)
        self.assertEqual(summary["layout_kl_max_nats"], stats["kl_max_nats"])
        self.assertEqual(summary["tv_limit_max"], stats["tv_max"])
        self.assertEqual(stats["exact_logodds_vetoes"], 1)
        self.assertEqual(stats["coord_vetoes"], 0)
        self.assertFalse(veto.any())
        # A third, unobserved winner is disallowed even on an unstable site.
        x = base.copy()
        x[-1] = [0., .01, .02]
        stats, veto = gate.audit(x, labels)
        self.assertLess(stats["tv_max"], summary["tv_limit_max"])
        self.assertEqual(stats["unseen_winners"], 1)
        self.assertEqual(stats["coord_vetoes"], 1)
        np.testing.assert_array_equal(veto, np.arange(11) == 10)

    def test_mass_gate_distinguishes_tail_from_large_cumulative_change(self):
        # A small tail change can exceed its own coordinate noise. Conversely,
        # simultaneous changes within coordinate limits can move too much mass.
        base = np.array([[1., 0., -20.], [1., 0., 0.]])
        a = np.array([[1., .25, -20.], [1., .5, 0.]])
        b = np.array([[1., .25, -20.], [1., 0., .5]])
        gate = Gate(base, [a] + [base]*14 + [b])
        x = np.array([[1., 0., -22.], [1., .5, .5]])
        stats, veto = gate.audit(x, [0, 0])
        self.assertEqual(stats["exact_logodds_vetoes"], 2)
        self.assertEqual(stats["coord_vetoes"], 1)
        self.assertEqual(stats["tv_vetoes"], 1)
        self.assertEqual(veto.tolist(), [False, True])

    def test_zero_noise_and_frozen_baseline(self):
        base = np.array([[0., 1.], [0., 1.]])
        gate = Gate(base, [base]*16)
        x = base + 7.
        base.fill(100.)
        stats, veto = gate.audit(x, [0, 0])
        self.assertEqual(stats["exact_logodds_vetoes"], 0)
        self.assertEqual(stats["tv_max"], 0.)
        self.assertFalse(veto.any())
        x[1, 0] += 1e-10
        stats, veto = gate.audit(x, [0, 0])
        self.assertEqual(veto.tolist(), [False, True])
        self.assertEqual(stats["coord_vetoes"], 1)
        self.assertAlmostEqual(stats["tv_max"], 1/(1+np.exp(1-1e-10)) - 1/(1+np.exp(1)),
                               delta=1e-15)

    def test_bounds_are_per_prefix(self):
        p = np.array([[.8, .1, .1], [.8, .1, .1]])
        q = np.array([[.7, .2, .1], [.79, .11, .1]])
        x = np.array([[.75, .15, .1], [.75, .15, .1]])
        gate = Gate(np.log(p), [np.log(q)]*16)
        stats, veto = gate.audit(np.log(x), [1, 2])
        self.assertAlmostEqual(gate.summary()["tv_limit_max"], .1)
        self.assertAlmostEqual(gate.summary()["tv_limit_mean"], .055)
        self.assertAlmostEqual(stats["tv_mean"], .05)
        self.assertEqual(veto.tolist(), [False, True])

    def test_invalid(self):
        base = np.array([[.2, .3]])
        for seq in ([base]*15, [base]*17, [base]*15+[base[:, :1]], [base]*15+[base*np.nan]):
            with self.assertRaises(ValueError):
                Gate(base, seq)
        gate = Gate(base, [base]*16)
        for logits, targets in ((base, []), (base, [-1]), (base[:, :1], [0]), (base*np.nan, [1])):
            with self.assertRaises(ValueError):
                gate.audit(logits, targets)
