"""Checks for the exploratory, two-coefficient intervention in 122."""
from copy import deepcopy
from unittest import TestCase

import numpy as np

import boundary122 as check


class Boundary(TestCase):
    def test_edit_is_exact_and_detached(self):
        model = check.study.load_model()
        saved = deepcopy(model)
        new = check._variants(model)
        self.assertEqual(model, saved)
        for variant, base in [('without', 'learned'), ('transplant', 'kept')]:
            changed = new[variant]['weights']
            before = model[base]['weights']
            self.assertEqual([j for j, pair in enumerate(zip(changed, before, strict=True))
                              if pair[0] != pair[1]], list(check.SLOTS))
            self.assertIsNot(changed, before)

    def test_only_rejected_rows_change_and_time_is_clipped(self):
        rank = check.study.rank
        model = check.study.load_model()
        new = check._variants(model)
        values = np.zeros((16, 8))
        values[:, 0] = np.arange(16)
        values[8, 0] = values[7, 0]  # Tied for eighth, only seven strictly ahead.
        x, _ = rank.features(values, np.zeros((16, len(rank.HISTORY))))
        for left, time in [(2, -.8), (10, 0.), (31, 1.)]:
            change = rank.loss(new['without'], x, left)-rank.loss(model['learned'], x, left)
            a, b = [model['learned']['weights'][j] for j in check.SLOTS]
            np.testing.assert_allclose(change, (np.arange(16) > 8)*(a+time*b), atol=1e-12)
            np.testing.assert_allclose(rank.loss(model['kept'], x, left)-
                                       rank.loss(new['transplant'], x, left), change, atol=1e-12)

    def test_overlapping_hits_distinct_from_overlapping_gains(self):
        tasks = [dict(error=dict(zip((*check.BASES, *check.EDITS), bits, strict=True)))
                 for bits in [(0, 0, 0, 0, 1), (1, 0, 1, 1, 0), (1, 1, 0, 0, 0)]]
        a = check._summary(tasks)
        self.assertEqual(a['without']['protected'], 2)
        self.assertEqual(a['without']['against']['learned']['common_gains'], 0)
        self.assertEqual(a['without']['against']['learned']['common'], 1)
        self.assertEqual(a['transplant']['against']['learned']['common_gains'], 1)
        self.assertEqual(a['transplant']['against']['learned']['new_gains'], 1)
        self.assertEqual(a['transplant']['protected'], 3)
