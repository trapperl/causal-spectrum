import unittest

import numpy as np

import bands_audit as audit


class TieReplay(unittest.TestCase):
    def test_saved_inputs_only_and_original_route_unchanged(self):
        seed = 20600003
        x, y = audit.bands._train(seed, audit.bands._layout(seed))
        route = audit.bands._choose(audit.bands._counts(x, y))
        original = route.copy()
        updated, edits = audit.alternative(x, y, route)
        np.testing.assert_equal(route, original)
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0]['top'], [84, 97])
        self.assertEqual(edits[0]['outcomes'], [46, 0, 0])
        self.assertEqual(updated[0, 1, 39], 97)
        self.assertEqual(int((route != updated).sum()), 1)

    def test_unique_maximum_kept(self):
        x = np.zeros((12, audit.grid.CMD+1), dtype='u1')
        x[:, :audit.grid.CMD] = np.arange(len(x))[:, None] % 3
        x[:, audit.grid.MIDDLE] = 1
        y = np.zeros(len(x), 'u1')
        route = np.zeros((2, 3, 64), 'u1')
        route[0, 1, 0] = audit.grid.MIDDLE
        updated, changes = audit.alternative(x, y, route)
        np.testing.assert_equal(updated, route)
        self.assertEqual(changes, [])
