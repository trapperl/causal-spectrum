from itertools import product
from unittest import TestCase

import numpy as np

from dimensions116 import components


def simulate(x, links):
    counts = np.bincount([links[i] for i in np.flatnonzero(x)], minlength=len(x))
    y = x.copy()
    for i, j in enumerate(links):
        if x[i] and not x[j] and counts[j] == 1:
            y[i], y[j] = 0, 1
    return y


class Dimension(TestCase):
    def test_counts_and_free_coordinates(self):
        rng = np.random.default_rng(116)
        for _ in range(120):
            choices = {i: tuple(rng.choice([j for j in range(7) if j != i],
                                           size=2, replace=False)) for i in range(7)}
            x = rng.integers(2, size=7)
            y = simulate(x, [a for a, b in choices.values()])
            result = components(choices, x, y)
            if result is None:
                continue
            free, sizes = result
            matches = []
            for bits in product((0, 1), repeat=7):
                if np.array_equal(y, simulate(x, [choices[i][v] for i, v in enumerate(bits)])):
                    matches.append(bits)
            self.assertEqual(len(matches), 2**len(sizes))
            self.assertEqual(free, set(np.flatnonzero(np.any(matches, axis=0))))
            self.assertEqual(sum(sizes), len(free))

    def test_skip_nonbinary_arrival(self):
        options = {i: (3, 4+i) for i in range(3)}
        x = np.array([1, 1, 1, 0, 0, 0, 0])
        self.assertIsNone(components(options, x, x))

    def test_two_grains_can_flip_together(self):
        options = {0: (2, 3), 1: (2, 3)}
        x = np.array([1, 1, 0, 0])
        self.assertEqual(components(options, x, x), ({0, 1}, [2]))

