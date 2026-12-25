"""133. Compare the packed calculation with explicit counterfactual simulation."""
from unittest import TestCase

import numpy as np

import influence133 as signal
import motion129 as motion
import world129 as world


class Influence(TestCase):
    def test_actual_flips_and_first_divergence(self):
        # Flip all 1,152 directions independently, including unvisited links.
        e = world.episode('stress', 133, 1)
        x, links = e.start, e.labels
        n = links.size
        alternatives = links ^ np.eye(n, dtype=bool).reshape(n, 24, 24, 2)
        changed = np.broadcast_to(x, (n, 24, 24))
        seen = np.zeros(n, bool)
        expected = np.zeros((3, n), int)
        for b in e.commands[0]:
            expected[0] += motion.observed_np(x, b).ravel()
            original = motion.step_np(x, links, b)
            # One changed proposal on the current unperturbed board.
            single = motion.step_np(x, alternatives, b)
            expected[1] += (single != original).any((1, 2))
            # Permanently changed map, with its own trajectory.
            changed = motion.step_np(changed, alternatives, b)
            seen |= (changed != original).any((1, 2))
            expected[2] += seen
            x = original
        result = signal.signals(links, e.start[:, None], e.commands[:, None])
        np.testing.assert_array_equal(np.asarray(result).reshape(3, n), expected)

    def test_mixed_commands_and_word_boundaries(self):
        links = world.episode('smoke', 183, 2).labels
        rng = np.random.default_rng(133901)
        for k in (1, 7, 32, 33, 65):
            start, commands = world._forecasts(rng, (2, k))
            expected = np.zeros((3, *links.shape), int)
            seen = np.zeros((2, k, 24, 24, 2), bool)
            x = start
            for b in commands.transpose(2, 0, 1):
                visits = motion.observed_np(x, b)
                active = visits.copy()
                for d, axis in enumerate((-1, -2)):
                    active[..., d] &= (~np.roll(x, 1, axis) | ~np.roll(x, -1, axis))
                seen |= active
                for j, mask in enumerate((visits, active, seen)):
                    expected[j] += mask.sum(axis=1)
                x = motion.forecast_np(x, links[:, None], b)
            result = signal.signals(links, start, commands)
            np.testing.assert_array_equal(result, expected)
            self.assertEqual(int(result[0].sum()), 2*k*world.GRAINS*world.HORIZON)

    def test_seam_and_collisions(self):
        # The origins at 23 and 1 collide at 0 forever, and toggling either
        # direction would break the collision on the first step.
        start = np.zeros((1, 1, 24, 24), bool)
        start[0, 0, 0, [23, 1]] = True
        links = np.zeros((1, 24, 24, 2), bool)
        links[0, 0, 23, 0] = True
        b = np.zeros((1, 1, 16), int)
        for j in range(2):
            if j:
                start = start.swapaxes(2, 3)
                links = links.swapaxes(1, 2)[..., ::-1]
            results = signal.signals(links, start, b+j)
            for scores in results:
                np.testing.assert_array_equal(scores[..., j], start[:, 0]*16)
                self.assertFalse(scores[..., 1-j].any())

    def test_blocked_both_sides_and_delayed_use(self):
        start = np.zeros((2, 1, 24, 24), bool)
        start[0] = True
        start[1, 0, 3] = True  # no horizontal landing available
        links = np.ones((2, 24, 24, 2), bool)
        b = np.zeros((2, 1, 16), int)
        b[..., -1] = 1
        freq, active, temporal = signal.signals(links, start, b)
        np.testing.assert_array_equal(freq[..., 0], 15*start[:, 0])
        np.testing.assert_array_equal(freq[..., 1], start[:, 0])
        self.assertFalse(active[0].any() or active[..., 0].any())
        self.assertEqual(int(active[1, ..., 1].sum()), 24)
        np.testing.assert_array_equal(temporal, active)

    def test_repeated_use_only_starts_one_clock(self):
        start = np.zeros((1, 1, 24, 24), bool)
        start[0, 0, 4, 0] = True
        links = np.zeros((1, 24, 24, 2), bool)
        links[0, 4, 0, 0] = True  # oscillate between 0 and 1
        freq, active, temporal = signal.signals(links, start, np.zeros((1, 1, 16), bool))
        np.testing.assert_array_equal(freq, active)
        np.testing.assert_array_equal(active[0, 4, :2, 0], [8, 8])
        np.testing.assert_array_equal(temporal[0, 4, :2, 0], [16, 15])
        self.assertEqual(int(temporal.sum()), 31)

    def test_reject_invalid_inputs(self):
        e = world.episode('smoke', 33, 2)
        k, x, b = e.labels, e.start[:, None], e.commands[:, None]
        for args in [(k, x, b+2), (k, x, b-2), (k, x, b.astype(float)),
                     (k[:, 1:], x, b), (k.astype(int), x, b), (k, x.astype(int), b),
                     (k, x[:, :0], b[:, :0]), (k[:0], x[:0], b[:0]), (k, x, b[..., 1:]),
                     (k, x[:1], b), (k, e.start, e.commands)]:
            with self.assertRaises(ValueError):
                signal.signals(*args)
