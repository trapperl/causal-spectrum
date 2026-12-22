"""Tests of unlabeled response groups and their use in both training stages."""
import unittest

import numpy as np

from .discovery import calibration, differences, fit_graph, fit_latent, graph_partition
from .model import response_kernel
from .separation import context_delta
from .world import STATES, observed_effects, split_layouts, train_batch


class DiscoveryTests(unittest.TestCase):
    def test_graph_components_and_orthogonal_change_of_basis(self):
        # Each pair of orthogonal endpoints is connected through a bridge.
        half = np.array([[1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        x = np.vstack([half, -half])
        expected = np.array([1, 1, 1, -1, -1, -1])
        rotation, _ = np.linalg.qr(np.random.default_rng(29).normal(size=(3, 3)))
        for data in (x, x @ rotation):
            samples = data[:, None, :]
            groups = fit_graph(samples)
            labels = groups.assign(samples, np.array([0]))[:, 0]
            np.testing.assert_array_equal(labels * labels[0], expected)
        extra = np.vstack([x, [0., 0., 1.]])
        prototypes, values = graph_partition(extra)
        self.assertEqual(len(prototypes), 3)
        self.assertEqual(np.isclose(values, 1.).sum(), 3)
        with self.assertRaisesRegex(ValueError, '3 groups'):
            fit_graph(extra[:, None, :])

    def test_graph_transfer_and_zero_sum_control(self):
        x, y = calibration(11)
        self.assertEqual(x.shape, (8 * 64, 4, 256))
        test_x, test_y = train_batch(np.random.default_rng(43), split_layouts()['test'], 256)
        train, test = differences(x, y), differences(test_x, test_y)
        displays = np.arange(4)
        for transform in (np.ones(256), np.tile([1., -1.], 128)):
            groups = fit_graph(train * transform)
            # Only for scoring, fix the group permutation once on calibration.
            codes = groups.assign(train * transform, displays)
            orientation = codes[0] * observed_effects(x, y)[0]
            actual = groups.assign(test * transform, displays)
            np.testing.assert_array_equal(actual * orientation, observed_effects(test_x, test_y))
            if transform[1] < 0:
                np.testing.assert_array_equal((test * transform).sum(-1), 0.)

    def test_label_exchanges_leave_both_objectives_unchanged(self):
        codes = STATES
        swapped = codes * np.array([1, -1, -1, 1], dtype=np.float32)
        targets = np.random.default_rng(8).normal(size=(len(codes), 4, 64))
        np.testing.assert_allclose(response_kernel(codes, 'spectral'),
                                   response_kernel(swapped, 'spectral'), atol=1e-6)
        np.testing.assert_allclose(context_delta(targets, codes), context_delta(targets, swapped))

    def test_latent_split_and_repeated_displays(self):
        # Each display's strongest variation is along a different feature.
        x = STATES[:, :, None] * np.eye(4) + 0.1
        groups = fit_latent(x)
        codes = groups.assign(x, np.arange(4))
        orientation = codes[0] * STATES[0]
        np.testing.assert_array_equal(codes * orientation, STATES)
        displays = np.array([2, 0, 2, 1])
        np.testing.assert_array_equal(groups.assign(x[:, displays], displays), codes[:, displays])
        with self.assertRaisesRegex(ValueError, 'Collapsed'):
            fit_latent(np.ones_like(x))

    def test_hidden_features_and_skipped_queries(self):
        from .discovery import hidden
        from .discovery_train import group_contrast
        from .model import JEPA, normalize
        teacher = JEPA(31)
        x, y = train_batch(np.random.default_rng(41), split_layouts()['train'], 64)
        h = hidden(teacher, y)
        out = normalize(h @ teacher.teacher['v'] + teacher.teacher['c'])[0]
        np.testing.assert_allclose(teacher.targets(y), out, atol=1e-6)
        codes = observed_effects(x, y)
        codes[:, 0] = 1.
        direction = group_contrast(out, codes)
        np.testing.assert_array_equal(direction[:, 0], 0.)
        np.testing.assert_allclose(direction[:, 1:], context_delta(out[:, 1:], codes[:, 1:]))

    def test_layouts_and_reporting(self):
        from .discovery_evaluate import layouts
        from .discovery_audit import orient
        earlier = np.random.default_rng(104729).permutation(16**4)[:1216]
        validation, test = layouts()
        self.assertEqual((len(validation), len(test)), (64, 128))
        old = (earlier[:, None] // (16 ** np.arange(4))) % 16
        self.assertEqual(len(np.unique(np.vstack([old, validation, test]), axis=0)), 1408)
        signs = np.array([1, -1, -1, 1])
        np.testing.assert_array_equal(orient(STATES * signs, STATES), signs)
