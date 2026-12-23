"""Scalar oracle, known experiments and CUDA parity for 024."""
from itertools import combinations, permutations, product
import unittest

import numpy as np

import scientist_plan as plan


def oracle(curves, target):
    """Simulate each path from scratch with physical commands and Python integers."""
    scores, costs, signals = [], [], []
    for path in product((-1., -.5, 0., .5, 1.), repeat=4):
        position = [0]*len(curves)
        z, score, signal = 0., 0, []
        for command in path:
            z = (z+command)/2
            signal.append(int(32*z))
            for i, row in enumerate(curves):
                value = float(row[int(32*abs(z))])
                position[i] += round(4096*value)*((z > 0)-(z < 0))
            score += sum((a-b)**2 for a, b in combinations(position, 2))
        scores.append(score)
        costs.append((position[0]-round(4096*float(target)))**2)
        signals.append(signal)
    return tuple(np.array(x, np.int64) for x in (scores, costs, signals))


class ScientistPlanTests(unittest.TestCase):
    def test_volume_against_numpy_determinants(self):
        rng = np.random.default_rng(246)
        bank = rng.uniform(-.06, .06, (3, 10, 33))
        bank[:, :, 0] = 0.
        bank[0, :, 16] = np.arange(10)*.5/64
        # Use ordinary matrix multiplication and the covariance of four
        # differences of five independently noisy frames.
        a = np.diff(np.eye(5, dtype=np.int64), axis=0)
        expected = []
        for rows in bank:
            delta = np.round((rows[::2]-rows[1::2])*64).astype(np.int64)
            d = delta.T[abs(plan.SIGNAL)]*np.sign(plan.SIGNAL)[..., None]
            gram = d @ d.swapaxes(-1, -2) + 5*(a @ a.T)
            expected.append(np.rint(np.linalg.det(gram)).astype(np.int64))
        actual = plan.volume(bank)
        np.testing.assert_array_equal(actual, np.stack(expected), strict=True)
        np.testing.assert_array_equal(actual[:, 312], np.full(3, 5**5))

    def test_volume_clipping_and_large_determinants(self):
        rng = np.random.default_rng(247)
        rows = rng.uniform(-4., 4., (10, 33))
        # Evaluate the Leibniz formula with integer arithmetic. For the
        # larger determinants floating-point rounding may lose units.
        gram = np.broadcast_to(np.array([[10,-5,0,0], [-5,10,-5,0],
                                         [0,-5,10,-5], [0,0,-5,10]], np.int64),
                               (625, 4, 4)).copy()
        for i in range(0, 10, 2):
            q = np.array([min(48, max(-48, round((a-b)*64)))
                          for a, b in zip(rows[i], rows[i+1])], np.int64)
            signed = np.sign(plan.SIGNAL)*q[abs(plan.SIGNAL)]
            gram += signed[:, :, None] @ signed[:, None, :]
        expected = np.zeros(625, np.int64)
        for order in permutations(range(4)):
            inv = sum(a > b for a, b in combinations(order, 2))
            expected += (-1)**inv * gram[:, range(4), order].prod(axis=1)
        np.testing.assert_array_equal(plan.volume(rows[None])[0], expected, strict=True)

    def test_signal_and_known_disagreement(self):
        expected = np.array(list(product(range(5), repeat=4)), np.int64)
        np.testing.assert_array_equal(plan.ACTIONS, expected, strict=True)
        np.testing.assert_array_equal(plan.SIGNAL[0], [-16, -24, -28, -30])
        np.testing.assert_array_equal(plan.SIGNAL[-1], [16, 24, 28, 30])
        # Linear vs zero. All-positive commands place the linear glider at
        # 8/16, 20/16, 34/16 and 49/16. Reversing all signs ties for best.
        bank = np.zeros((1, 2, 33))
        bank[0, 0] = np.arange(33)/32
        scores = plan.scores(bank)[0]
        self.assertEqual(scores[624], (8**2+20**2+34**2+49**2)*256**2)
        self.assertEqual(scores[0], scores[624])
        self.assertEqual(scores.argmax(), 0)
        self.assertEqual(scores[312], 0)
        costs = plan.goals(bank[:, 0], np.array([49/16]))[0]
        self.assertEqual(costs.argmin(), 624)
        self.assertEqual(costs[624], 0)

    def test_all_paths_against_scalar_pairs(self):
        curves = np.random.default_rng(241).uniform(-4, 4, (3, 7, 33))
        curves[:, :, 0] = 0
        targets = np.array([1.12345, -3.711, 0.])
        scores = plan.scores(curves)
        costs = plan.goals(curves[:, 0], targets)
        for i, (rows, goal) in enumerate(zip(curves, targets)):
            expected, losses, signals = oracle(rows, goal)
            np.testing.assert_array_equal(scores[i], expected, strict=True)
            np.testing.assert_array_equal(costs[i], losses, strict=True)
            np.testing.assert_array_equal(plan.SIGNAL, signals, strict=True)
        np.testing.assert_array_equal(scores, plan.scores(curves[:, ::-1]), strict=True)

    def test_ties_to_even_per_displacement(self):
        bank = np.full((1, 2, 33), .5/4096)
        bank[:, 0] *= 3.
        bank[:, :, 0] = 0
        self.assertEqual(plan.scores(bank)[0, 624], 2**2+4**2+6**2+8**2)
        self.assertEqual(plan.goals(bank[:, 0], [-2.5/4096])[0, 0], (-8+2)**2)
        self.assertFalse(plan.scores(bank[:, [0, 0]]).any())

    def test_extremes_int64_and_no_wrap(self):
        bank = np.full((1, 12, 33), 4.)
        bank[:, 6:] *= -1.
        bank[:, :, 0] = 0
        self.assertEqual(plan.scores(bank)[0, 0], 36*30*(8*4096)**2)
        self.assertEqual(plan.goals(bank[:, 0], [32.])[0, 0], (48*4096)**2)

    def test_bad_inputs(self):
        bank = np.ones((2, 2, 33))
        for arr in (bank[:, :1], bank[:, :, :-1], bank[0], bank[:0],
                    np.zeros((1, 13, 33)), bank*np.inf, bank*4.01, bank*1j):
            with self.assertRaises(ValueError):
                plan.scores(arr)
            with self.assertRaises(ValueError):
                plan.volume(arr)
        for row, goal in ((bank, [0, 0]), (bank[0], [0]), (bank[0], [np.nan, 0]),
                          (bank[0], [-33, 1]), (bank[0]*-5, [0, 0])):
            with self.assertRaises(ValueError):
                plan.goals(row, goal)

    def test_cuda_all_scores_and_costs(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch absent')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        rng = np.random.default_rng(242)
        bank = rng.uniform(-4., 4., (64, 12, 33))
        bank[:, :, 0] = 0.
        targets = rng.uniform(-32., 32., 64)
        for fn, args in ((plan.scores, (bank,)), (plan.goals, (bank[:, 0], targets)),
                         (plan.volume, (bank[:, :10],))):
            gpu = fn(*args, torch=torch, verify=True)
            np.testing.assert_array_equal(gpu, fn(*args), strict=True)


if __name__ == '__main__':
    unittest.main()
