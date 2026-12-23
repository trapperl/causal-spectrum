"""Independent scalar rollout and policy checks for 012."""
from itertools import product
import math
import unittest

import numpy as np

import glide_plan as planner


def scalar_scores(weights, pos, vel, goal):
    """Direct evaluation, recomputing each sequence from its initial state."""
    w = [[round(float(z)*4096) for z in row] for row in weights]
    target = [round(float(z)*256) % 8192 for z in goal]
    offsets = ((0, 0), (256, 0), (-256, 0), (0, 256), (0, -256))
    all_costs = []
    for sequence in product(range(5), repeat=4):
        p = [round(float(z)*256) % 8192 for z in pos]
        v = [round(float(z)*256) for z in vel]
        total = 0
        for action in sequence:
            features = [256, *v, *offsets[action]]
            for z in p:
                angle = 2*math.pi*z/8192
                features.extend((round(256*math.sin(angle)), round(256*math.cos(angle))))
            v = [max(-1536, min(1536, round(sum(f*r[i] for f, r in zip(features, w))/4096)))
                 for i in range(2)]
            p = [(p[i]+v[i]) % 8192 for i in range(2)]
            for i in range(2):
                absolute = abs(p[i]-target[i])
                total += min(absolute, 8192-absolute)**2
        all_costs.append(total + 2*(v[0]**2 + v[1]**2))
    return np.array(all_costs, np.int64)


def dynamics(n):
    w = np.zeros((n, 9, 2))
    w[:, 1:3] = np.eye(2)
    w[:, 3:5] = np.eye(2)
    return w


def random_panel(n):
    rng = np.random.default_rng(12012)
    w = rng.normal(size=(n, 9, 2))
    pos = rng.uniform(-32, 64, size=(n, 2))
    vel = rng.uniform(-8, 8, size=(n, 2))
    goal = rng.uniform(-32, 64, size=(n, 2))
    return w, pos, vel, goal


class PlannerTests(unittest.TestCase):
    def test_all_scores_match_independent_rollouts(self):
        panel = random_panel(4)
        expected = np.stack([scalar_scores(*row) for row in zip(*panel)])
        np.testing.assert_array_equal(planner.CANDIDATES, list(product(range(5), repeat=4)))
        np.testing.assert_array_equal(planner.costs(*panel), expected, strict=True)
        np.testing.assert_array_equal(planner.select(*panel), expected.argmin(axis=1)//125)

    def test_no_control_ties_and_half_period(self):
        zero = np.zeros((2, 9, 2))
        panel = zero, [[0, 0], [8, 3]], [[1, 2], [0, 0]], [[16, 16], [8, 3]]
        result = planner.costs(*panel)
        self.assertTrue((result[0] == 4*2*4096**2).all())
        self.assertTrue((result[1] == 0).all())
        np.testing.assert_array_equal(planner.select(*panel), [0, 0])
        np.testing.assert_array_equal(planner.greedy(*panel), [0, 0])

    def test_wrapped_direction_and_rotated_controls(self):
        w = dynamics(3)
        w[2, 3:5] = [[0, -1], [1, 0]]
        panel = w, [[31, 2], [0, 0], [4, 30]], np.zeros((3, 2)), [[0, 2], [0, -1], [5, 30]]
        np.testing.assert_array_equal(planner.greedy(*panel), [1, 4, 3])
        np.testing.assert_array_equal(planner.select(*panel), [1, 4, 3])
        position, velocity = planner.predict(*panel[:3], [1, 4, 3])
        np.testing.assert_array_equal(position, [[0, 2], [0, 31], [5, 30]])
        np.testing.assert_array_equal(velocity, [[1, 0], [0, -1], [1, 0]])

    def test_brakes_before_reaching_goal(self):
        panel = dynamics(1), [[0, 0]], [[3, 0]], [[3, 0]]
        # Greedy coasts and hits x=3 immediately, then cannot stop. The
        # planner brakes to x=2,3,3,3 at speeds 2,1,0,0.
        self.assertEqual(planner.greedy(*panel)[0], 0)
        scores = planner.costs(*panel)
        np.testing.assert_array_equal(planner.CANDIDATES[scores.argmin()], [2, 2, 2, 0])
        self.assertEqual(scores.min(), 256**2)
        self.assertEqual(planner.select(*panel)[0], 2)

    def test_signed_rounding_and_speed_cap(self):
        w = np.zeros((5, 9, 2))
        w[:, 0, 0] = np.array([8, 24, 40, 56, 32768])/4096
        w[:, 0, 1] = -w[:, 0, 0]
        zero = np.zeros((5, 2))
        p, v = planner.predict(w, zero, zero, [0]*5)
        expected = np.array([[0, 0], [2, -2], [2, -2], [4, -4], [1536, -1536]])
        np.testing.assert_array_equal(v*256, expected)
        np.testing.assert_array_equal(p*256, expected % 8192)

    def test_shape_range_and_nonfinite_rejection(self):
        w, p, v, g = random_panel(2)
        for panel in ((w[:, 1:], p, v, g), (w, p[0], v, g), (w, p, v, g*np.nan),
                      (w*1e25, p, v, g), (w, p, v[:1], g)):
            with self.assertRaises(ValueError):
                planner.costs(*panel)
        with self.assertRaises(ValueError):
            planner.predict(w, p, v, [2, 5])

    def test_cuda_exact_costs(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch absent')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        panel = random_panel(128)
        panel[0][0] = 0
        panel[0][1] = 0
        panel[0][1, 0] = [24/4096, -24/4096]
        cpu = planner.costs(*panel)
        gpu = planner.costs(*panel, torch=torch, verify=True)
        np.testing.assert_array_equal(gpu, cpu, strict=True)
        np.testing.assert_array_equal(planner.select(*panel, torch=torch), cpu.argmin(axis=1)//125)


if __name__ == '__main__':
    unittest.main()
