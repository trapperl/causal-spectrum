"""Independent fixed-point controls for symbolic four-command search."""
from itertools import product
import math
import unittest

import numpy as np

import glide_plan
import inquiry_math as laws
import inquiry_plan as planner


def panel(n):
    rng = np.random.default_rng(2097302)
    w = rng.normal(0., .43, (n, 9+laws.MAX, 2))
    terms = laws.TERMS[rng.integers(len(laws.TERMS), size=(n, laws.MAX))]
    terms[0] = [[1, -3, 1, 2, 1], [3, 0, 0, 1, 2], [0, 5, 0, 0, 0]]
    p = rng.uniform(-32, 64, (n, 2))
    v = rng.uniform(-8, 8, (n, 2))
    goal = rng.uniform(-32, 64, (n, 2))
    return w, terms, p, v, goal


def reference(weights, terms, position, velocity, goal):
    """Evaluate each complete path afresh with Python integers and ordinary trig."""
    w = [[round(float(x)*4096) for x in row] for row in weights]
    codes = terms.tolist()
    target = [round(float(x)*256) % 8192 for x in goal]
    buttons = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    scores = []
    for sequence in product(buttons, repeat=4):
        p = [round(float(x)*256) % 8192 for x in position]
        v = [round(float(x)*256) for x in velocity]
        cost = 0
        for ax, ay in sequence:
            phase = [x * math.tau/8192 for x in p]
            features = [256, *v, 256*ax, 256*ay]
            for angle in phase:
                features.extend((round(256*math.sin(angle)), round(256*math.cos(angle))))
            for i, j, cosine, speed, gate in codes:
                angle = i*phase[0] + j*phase[1]
                basis = round(256 * (math.cos(angle) if cosine else math.sin(angle)))
                value = round(basis * [256, *v][speed] / 256)
                features.append(value * [1, ax, ay][gate])
            raw = [sum(x*r[k] for x, r in zip(features, w)) for k in range(2)]
            v = [max(-1536, min(1536, round(x/4096))) for x in raw]
            p = [(x+dx) % 8192 for x, dx in zip(p, v)]
            diff = [abs(x-y) for x, y in zip(p, target)]
            cost += sum(min(d, 8192-d)**2 for d in diff)
        scores.append(cost + 2*sum(z*z for z in v))
    return np.array(scores, np.int64)


class InquiryPlanTests(unittest.TestCase):
    def test_null_matches_all_012_costs(self):
        w, code, p, v, goal = panel(8)
        expected = glide_plan.costs(w[:, :9], p, v, goal)
        # Both a zero extension and padded empty expressions have no effect.
        np.testing.assert_array_equal(planner.costs(w, code*0, p, v, goal), expected, strict=True)
        w[:, 9:] = 0
        np.testing.assert_array_equal(planner.costs(w, code, p, v, goal), expected, strict=True)

    def test_nonzero_against_independent_scalar_oracle(self):
        args = panel(5)
        expected = np.stack([reference(*row) for row in zip(*args)])
        actual = planner.costs(*args)
        np.testing.assert_array_equal(actual, expected, strict=True)
        self.assertFalse(np.array_equal(actual, glide_plan.costs(args[0][:, :9], *args[2:])))

    def test_known_action_gate_changes_policy_across_wrapped_edge(self):
        w = np.zeros((1, 9+laws.MAX, 2))
        w[0, 9, 0] = 1.
        code = np.zeros((1, laws.MAX, 5), int)
        code[0, 0] = [0, 2, 0, 0, 1]  # sin(2Y) * ax = ax at y = 4
        p, v, goal = np.array([[31., 4.]]), np.zeros((1, 2)), np.array([[0., 4.]])
        scores = planner.costs(w, code, p, v, goal)[0]
        self.assertEqual(scores[0], 4*256**2)  # coasting stays one pixel away
        self.assertEqual(scores[125], 0)  # 1,0,0,0 lands and stays on the target
        self.assertEqual(scores[250], 4*512**2)  # 2,0,0,0 moves away
        self.assertEqual(scores.argmin(), 125)

    def test_signed_ties_to_even_before_weighting(self):
        w = np.zeros((6, 9+laws.MAX, 2))
        w[:, 9, 0] = 1.
        code = np.zeros((6, laws.MAX, 5), int)
        code[:, 0] = [1, 0, 0, 1, 1]
        # The rounded sine is 128. The gate closes after the first command.
        p = np.tile([683/256, 0.], (6, 1))
        v = np.zeros_like(p)
        v[:, 0] = np.array([1, -1, 3, -3, 5, -5])/256
        scores = planner.costs(w, code, p, v, p)
        np.testing.assert_array_equal(scores[:, 125], [0, 0, 16, 16, 16, 16])

    def test_invalid_expression_and_range(self):
        w, code, p, v, goal = panel(2)
        malformed = code.copy()
        malformed[0, 0] = [2, 1, 0, 1, 3]
        for weights, terms, velocity in ((w, malformed, v), (w[:, :-1], code, v),
                                         (w, code, v*np.nan), (w, code, v+64),
                                         (w*1000, code, v)):
            with self.assertRaises(ValueError):
                planner.costs(weights, terms, p, velocity, goal)

    def test_cuda_exact_symbolic_costs(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch absent')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        args = panel(128)
        cpu = planner.costs(*args)
        gpu = planner.costs(*args, torch=torch, verify=True)
        np.testing.assert_array_equal(gpu, cpu, strict=True)


if __name__ == '__main__':
    unittest.main()
