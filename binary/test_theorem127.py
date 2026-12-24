"""127. Positive and negative examples including blocked destinations and cycles."""
from unittest import TestCase

import theorem127 as exact


class LandingGraphs(TestCase):
    def test_one_blocked_edge_end_can_start_a_chain(self):
        sites = [0, 1, 2]
        self.assertTrue(exact.criterion(6, (1, 3), sites))
        self.assertEqual(len({exact.response(6, (1, 3), sites, k) for k in range(8)}), 8)

    def test_hidden_collision_between_blocked_ends(self):
        sites = [0, 1, 2, 5]
        self.assertFalse(exact.criterion(6, (1, 3), sites))
        # Grains 0 and 2 both aim at 3, or both aim at occupied cells 1 and 5.
        self.assertEqual(exact.response(6, (1, 3), sites, 1),
                         exact.response(6, (1, 3), sites, 4))

    def test_parallel_edges_and_odd_cycle(self):
        for n in (4, 6):
            sites = list(range(0, n, 2))
            self.assertFalse(exact.criterion(n, (1, 3), sites))
            self.assertEqual(exact.response(n, (1, 3), sites, 0),
                             exact.response(n, (1, 3), sites, (1 << n)-1))

    def test_exhaustive_counts(self):
        self.assertEqual(exact.check(), dict(
            one_board=dict(panels=8184, assignments=179604, injective=3405),
            two_boards=dict(schedules=15579, maps=468300, recoverable=4179),
            stripe_pairs=66))
