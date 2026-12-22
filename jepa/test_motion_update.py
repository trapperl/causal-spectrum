"""Prevent lookahead, forced guesses, or reliance on the order of the bank."""
import unittest

import numpy as np

from .motion_update import POLICIES, WARM, predict, proposal


class UpdateTests(unittest.TestCase):
    def test_first_prediction_cannot_see_outcome(self):
        a = np.zeros((WARM + 4, 2, 3))
        a[:, :, 0] = 1
        b = a.copy()
        b[WARM:] = [0, 1, 0]
        for policy in POLICIES:
            np.testing.assert_array_equal(predict(a, policy)[0], predict(b, policy)[0])
        np.testing.assert_array_equal(predict(b, 'recent')[:, 0], [0, -1, 1, 1])
        np.testing.assert_array_equal(predict(b, 'freeze')[:, 0], [0, 0, 0, 0])
        np.testing.assert_array_equal(predict(b, 'last')[:, 0], [0, 1, 1, 1])

    def test_unknown_and_close_calls(self):
        x = np.array([[.3, .1, .0], [.98, .94, .1], [.1, .65, .1]])
        np.testing.assert_array_equal(proposal(x), [-1, -1, 1])
        np.testing.assert_array_equal(proposal(x[:, [1, 0, 2]]), [-1, -1, 0])

    def test_single_anomaly_recovers(self):
        x = np.zeros((WARM + 4, 1, 2))
        x[:, :, 0] = 1
        x[WARM] = [0, 1]
        np.testing.assert_array_equal(predict(x, 'recent')[:, 0], [0, -1, 0, 0])
