"""Checks for the relay world's splits, observable outcomes and rollout gradients."""
from itertools import combinations, permutations, product
import unittest

import numpy as np

from .model import response_kernel
from .relay import (ARCHITECTURES, MATCHED_PATHS, TEST_PATHS, TRAIN_PATHS,
                    Relay, outcomes, relay_batch)
from .world import STATES, observed_effects, split_layouts


class RelayWorldTests(unittest.TestCase):
    def test_routes_and_reversals(self):
        train, test, matched = (set(map(tuple, paths)) for paths in
                                (TRAIN_PATHS, TEST_PATHS, MATCHED_PATHS))
        all_paths = {(i, j, k) for i, j, k in product(range(4), repeat=3) if i != j}
        self.assertEqual((len(train), len(test), len(matched)), (36, 12, 12))
        self.assertEqual(train | test, all_paths)
        self.assertFalse(train & test)
        self.assertEqual(matched, {p for p in train if len(set(p)) == 3})
        for subset in (matched, test):
            self.assertEqual({(i, j) for i, j, k in subset}, set(permutations(range(4), 2)))
            for i, j, k in subset:
                self.assertNotIn(k, (i, j))
                self.assertIn((j, i, k), subset)

    def test_rendered_panel(self):
        layouts = split_layouts()['train']
        rng = np.random.default_rng(912)
        for _ in range(8):
            history, future, paths = relay_batch(rng, layouts, 64)
            self.assertEqual(history.shape, (64, 4, 256))
            self.assertEqual(future.shape, (64, 6, 256))
            self.assertTrue(set(map(tuple, paths)) <= set(map(tuple, TRAIN_PATHS)))
            self.assertEqual({tuple(sorted(p[:2])) for p in paths}, set(combinations(range(4), 2)))
            # Decode the pulses by quadrant, independently of the simulator state.
            rest = history[:, -1:]
            diff = (history - rest).sum(1).reshape(64, 2, 8, 2, 8)
            signs = np.sign(diff.sum((2, 4)).reshape(64, 4))
            states, counts = np.unique(signs, axis=0, return_counts=True)
            np.testing.assert_array_equal(states, STATES)
            np.testing.assert_array_equal(counts, 4)
            expected = np.stack([signs[:, i] * signs[:, j] for i, j, k in paths], axis=1)
            np.testing.assert_array_equal(expected, outcomes(signs, paths))
            np.testing.assert_array_equal(observed_effects(history, future), expected)
            # Only the final action's lamp should change in the observed future.
            visible = (future - rest).reshape(64, 6, 2, 8, 2, 8).sum((3, 5)).reshape(64, 6, 4)
            np.testing.assert_array_equal(visible, 4 * expected[..., None] * np.eye(4)[paths[:, 2]])

    def test_response_geometry(self):
        responses = outcomes(STATES, TEST_PATHS)
        np.testing.assert_array_equal(responses, outcomes(-STATES, TEST_PATHS))
        self.assertEqual(len(np.unique(responses, axis=0)), 8)
        # The four-way interaction distinguishes classes but is orthogonal
        # to all six pairwise products that span the spectral projection.
        parity = STATES.prod(1)
        for arm, rank in [('exact', 7), ('spectral', 6)]:
            kernel = response_kernel(responses, arm)
            self.assertEqual(np.linalg.matrix_rank(kernel, tol=1e-5), rank)
            expected = parity if arm == 'exact' else np.zeros_like(parity)
            np.testing.assert_allclose(np.sqrt(rank) * (kernel @ parity), expected, atol=2e-6)


class RelayGradientTests(unittest.TestCase):
    def test_rollout_composition(self):
        model = Relay(21)
        history, _, _ = relay_batch(np.random.default_rng(24), split_layouts()['train'], 16)
        z, _ = model.encode(history)
        # The recurrent path is the original one-step predictor three times.
        recurrent, _ = model.rollout(z, TEST_PATHS, 'recurrent')
        for index, path in enumerate(TEST_PATHS):
            expected = z
            for action in path:
                expected = model.predict(expected)[0][:, action]
            np.testing.assert_allclose(recurrent[:, index], expected, atol=1e-6)
        # The multiplicative gate imposes input-order symmetry by construction.
        gated, _ = model.rollout(z, TEST_PATHS, 'gated')
        reverse, _ = model.rollout(z, TEST_PATHS[:, [1, 0, 2]], 'gated')
        np.testing.assert_allclose(gated, reverse, atol=1e-6)

    def test_frozen_target_directional_derivatives(self):
        rng = np.random.default_rng(6)
        history, future, paths = relay_batch(rng, split_layouts()['train'], 16)
        model = Relay(19)
        self.assertEqual(sum(p.size for p in model.params.values()), 1_009_088)
        model.params = {k: p.astype(np.float64) for k, p in model.params.items()}
        x = history.astype(np.float64)
        target = model.targets(future).astype(np.float64)
        kernel = response_kernel(observed_effects(history, future), 'spectral')
        strength, eps = 0.25, 1e-5
        for architecture in ARCHITECTURES:
            prediction, auxiliary, grads = model.loss_grad(x, target, paths, architecture,
                                                            kernel, strength)

            def objective():
                z, _ = model.encode(x)
                y, _ = model.rollout(z, paths, architecture)
                centered = z - z.mean(axis=0)
                gram = centered @ centered.T
                score = (gram * kernel).sum() / np.sqrt((gram**2).sum() + 1e-12)
                return ((target - y)**2).sum(axis=-1).mean() + strength * (1 - score)

            np.testing.assert_allclose(prediction + strength * auxiliary, objective(), atol=1e-8)
            for key, param in model.params.items():
                with self.subTest(architecture=architecture, parameter=key):
                    direction = rng.standard_normal(param.shape)
                    direction /= np.linalg.norm(direction)
                    try:
                        model.params[key] = param + eps * direction
                        high = objective()
                        model.params[key] = param - eps * direction
                        low = objective()
                    finally:
                        model.params[key] = param
                    np.testing.assert_allclose((high - low) / (2 * eps),
                                               (grads[key] * direction).sum(), atol=1e-8, rtol=1e-5)
