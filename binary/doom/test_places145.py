"""Synthetic location tests without coordinates, game files or a time index."""

import json
import unittest
from random import Random

from .places145 import MAX_NODES, Places


def view(a):
    return (a,)*40


def path(*values):
    return [view(a) for a in values]


class PlacesTests(unittest.TestCase):
    def test_match_is_independent_of_clock_and_uses_approach(self):
        a = path(0, 10, 140, 200, 245)
        b = path(250, 240, 140, 50)
        chart = Places.fit([a, b])
        left = chart.locate(a[:3])
        right = chart.locate(b[:3])
        self.assertEqual(left, chart.locate(path(220, 130, 100, 40)+a[:3]))
        self.assertNotEqual(left["node"], right["node"])
        self.assertEqual((left["distance"], right["distance"]), (3, 2))
        self.assertTrue(all(type(v) is int for v in left.values()))

    def test_shortest_directed_path_through_repeated_and_merged_places(self):
        # The common junction is reached at different times. It has a
        # short outgoing path in one trail and a longer path in the other.
        a = path(200, 0, 60, 130, 200, 240)
        b = path(0, 60, 130, 40)
        chart = Places.fit([a, b, b])
        self.assertEqual(chart.locate(a[:4]), chart.locate(b[:3]))
        self.assertEqual(chart.locate(a[:4])["distance"], 2)
        self.assertEqual(chart.locate(a[:3])["distance"], 3)
        self.assertEqual(chart.locate(a)["distance"], 1)
        self.assertEqual(chart.stats()["trails"], 3)
        self.assertEqual(chart.stats()["exits"], 2)
        self.assertEqual(chart.stats()["observations"], len(a)+2*len(b))

    def test_one_visit_does_not_create_fake_progress(self):
        chart = Places.fit([path(10)*12, path(12)*8])
        self.assertEqual(chart.stats()["nodes"], 1)
        self.assertEqual(chart.stats()["edges"], 1)
        self.assertEqual(chart.locate(path(10))["distance"], 1)
        self.assertEqual(chart.locate(path(10)*40), chart.locate(path(10)))
        self.assertEqual(chart.locate(path(255))["error"], 245)

    def test_ambiguous_and_extreme_distances_and_round_trip(self):
        trails = [path(0), path(254)]
        chart = Places.fit(trails)
        self.assertEqual(chart.locate(path(127))["margin"], 0)
        self.assertEqual(chart.locate(path(127))["error"], 127)
        self.assertEqual(chart.locate(path(0))["margin"], 254)
        self.assertEqual(chart.to_dict(), Places.fit(trails[::-1]).to_dict())
        copy = Places.from_dict(json.loads(json.dumps(chart.to_dict())))
        self.assertEqual(chart.stats(), copy.stats())
        self.assertEqual(chart.locate(path(245)), copy.locate(path(245)))

    def test_node_bound_and_reject_missing_or_unreachable_places(self):
        rng = Random(145)
        trail = [tuple(rng.randrange(256) for _ in range(40)) for i in range(MAX_NODES+10)]
        chart = Places.fit([trail])
        self.assertEqual(chart.stats()["nodes"], MAX_NODES)
        self.assertEqual(chart.locate(trail)["distance"], 1)
        for bad in ([], [[]], [[(0,)*39]], [path(256)]):
            with self.assertRaises(ValueError):
                Places.fit(bad)
        with self.assertRaises(ValueError):
            Places.from_dict(dict(chart.to_dict(), links=[]))
        with self.assertRaises(ValueError):
            chart.locate([])


if __name__ == "__main__":
    unittest.main()
