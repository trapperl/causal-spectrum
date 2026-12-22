"""Checks for held-out cluster agreement and label assignment."""
import unittest

from .count_metrics import score


class CountMetricTests(unittest.TestCase):
    def test_permuted_labels(self):
        y, g = [-1, 7, -1, 7], [42, -8, 42, -8]
        self.assertEqual(score(y, y, g, g), dict(ari=1., accuracy=100.))

    def test_label_map_uses_training_only(self):
        y = [0, 1, 0, 1]
        result = score(y, y, [3, 4, 3, 4], [4, 3, 4, 3])
        self.assertEqual(result, dict(ari=1., accuracy=0.))

    def test_tie_and_unseen_group(self):
        # Label -1 wins the training tie. The unseen group stays unmapped.
        for labels in ([5, -1], [-1, 5]):
            result = score(labels, [-1, -1, 5, -1], [6, 6], [6, 6, 6, 9])
            self.assertEqual(result['accuracy'], 50.)

    def test_more_clusters_than_outcomes(self):
        y, g = [0, 0, 1, 1], [4, 5, 6, 6]
        result = score(y, y, g, g)
        self.assertEqual(result['accuracy'], 100.)
        self.assertAlmostEqual(result['ari'], 4 / 7)

    def test_single_cluster(self):
        self.assertEqual(score([2], [2, 2], [7], [7, 7]), dict(ari=1., accuracy=100.))
        self.assertEqual(score([2], [1, 2], [7], [7, 7]), dict(ari=0., accuracy=50.))

    def test_crossed_partitions(self):
        y, g = [0, 0, 1, 1], [0, 1, 0, 1]
        self.assertAlmostEqual(score(y, y, g, g)['ari'], -.5)
