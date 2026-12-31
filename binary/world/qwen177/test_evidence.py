import json
import math
import unittest

import numpy as np

from binary.world.qwen177.evidence import Noise, scores


class NoiseTests(unittest.TestCase):
    def test_nested_looks_and_abstention(self):
        base = np.tile(np.array([10, 0, 0, 0], np.float32), (5, 1))

        def layouts():
            for i in range(8):
                x = base.copy()
                if i == 0:
                    x[:, 1] = 1
                if i == 7:
                    x[:, 2] = -2
                yield x
            for i in range(1, 9):
                x = base.copy()
                x[:, 1] = 4
                if i in (1, 2, 3, 5):
                    x[(1, 2, 3, 5).index(i), 2] = 3
                yield x

        check = Noise(base, layouts())
        info = check.summary()
        json.dumps(info, allow_nan=False)
        self.assertEqual(info["looks"], dict.fromkeys("1248", 1))
        self.assertEqual(info["abstentions"], 1)
        self.assertEqual(info["nonzero_allowances"], 8)
        self.assertEqual(info["max_allowance_nats"], 2)
        self.assertFalse(check.fail(base + 50).any())
        x = base.copy()
        x[:, 1] = 1
        x[:, 2] = 2
        x[1, 1] = 2  # exceeds reference even though the look reached four
        x[2, 3] = 0.00001  # exact coordinate within an otherwise noisy row
        self.assertEqual(check.fail(x).tolist(), [False, True, True, False, True])

    def test_top1_veto_and_no_epsilon(self):
        base = np.tile(np.array([0, 1], np.float32), (9, 1))
        flip = base[:, ::-1]
        check = Noise(base, iter([flip] * 16))
        self.assertEqual(check.summary()["layout_top1_unstable_prefixes"], 9)
        self.assertTrue(check.fail(flip).all())
        check = Noise(base, [base] * 16)
        x = base.copy()
        x[-1, 0] = 1e-10
        self.assertEqual(check.fail(x).tolist(), [False] * 8 + [True])

    def test_invalid_inputs(self):
        x = np.array([[0, 1]], np.float32)
        bad = np.array([[np.nan, 1]])
        for seq in ([x] * 15, [x] * 17, [x] * 15 + [bad], [x[:, :1]] * 16):
            with self.assertRaises(ValueError):
                Noise(x, seq)
        check = Noise(x, [x] * 16)
        with self.assertRaises(ValueError):
            check.fail(bad)
        with self.assertRaises(ValueError):
            scores(bad, x, [0])
        for y in ([-1], [2], [0.5], []):
            with self.assertRaises(ValueError):
                scores(x, x, y)

    def test_full_vocab_scores(self):
        p = np.array([[0.6, 0.3, 0.1], [0.4, 0.2, 0.4]])
        q = np.array([[0.6, 0.1, 0.3], [0.2, 0.5, 0.3]])
        base = np.log(p) + 1000
        test = np.log(q) - 1000
        labels = [1, 2]
        out = scores(base, test, labels)
        json.dumps(out, allow_nan=False)
        kl = (p * np.log(p / q)).sum(axis=1)
        self.assertAlmostEqual(out["kl_mean_nats"], kl.mean())
        self.assertAlmostEqual(out["kl_max_nats"], kl.max())
        self.assertAlmostEqual(out["ppl"], 1 / math.sqrt(.1 * .3))
        self.assertAlmostEqual(out["base_ppl"], 1 / math.sqrt(.3 * .4))
        self.assertEqual(out["top1_changes"], 1)
        self.assertEqual(out["top1_agreement"], .5)
        self.assertEqual(scores(base, base, labels)["kl_max_nats"], 0)


if __name__ == "__main__":
    unittest.main()
