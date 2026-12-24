from unittest import TestCase

import numpy as np

from scope_harmonic import estimate


class Harmonic(TestCase):
    def test_chain_across_seam_and_reversed_options(self):
        # Along row zero the five relevant sites are -1, -.5, 0, .5, 1.
        # The third material on either side must not dilute this signal.
        labels = np.full((48*48, 2), 2, 'u1')
        labels[[46, 47, 0, 1, 2]] = [(0, 0), (1, 0), (1, 0), (0, 1), (1, 1)]
        before = labels.copy()
        choice, confidence = estimate(labels)
        np.testing.assert_array_equal(labels, before)
        sites = [46, 47, 0, 1, 2]
        np.testing.assert_array_equal(choice[sites], [0, 1, 0, 1, 0])
        np.testing.assert_array_equal(confidence[sites], [1, .5, 0, .5, 1])

    def test_other_pairs_are_neither_evidence_nor_bridges(self):
        labels = np.full((48*48, 2), 2)
        labels[0] = (0, 1)
        labels[1] = (0, 2)
        labels[2] = (1, 2)
        labels[5] = (1, 0)
        labels[6] = (0, 0)
        choice, confidence = estimate(labels)
        np.testing.assert_array_equal(choice[[0, 1, 2, 5]], [0, 1, 1, 1])
        np.testing.assert_array_equal(confidence[[0, 1, 2, 5]], [0, 1, 1, 1])

    def test_whole_board_ambiguous_and_no_boundary(self):
        choice, confidence = estimate(np.tile([2, 0], (48*48, 1)))
        self.assertFalse(choice.any())
        self.assertFalse(confidence.any())

    def test_two_boundary_rows_have_linear_extension(self):
        labels = np.tile([0, 2], (48, 48, 1))
        labels[0] = 0
        labels[24] = 2
        choice, confidence = estimate(labels.reshape(-1, 2))
        distance = np.minimum(np.arange(48), 48-np.arange(48))
        signed = np.repeat(distance/12-1, 48)
        np.testing.assert_allclose(confidence, abs(signed), atol=1e-10)
        np.testing.assert_array_equal(choice, (signed > 0) & (signed < 1))

    def test_invalid_candidate(self):
        with self.assertRaises(ValueError):
            estimate(np.tile([1, 3], (48*48, 1)))
