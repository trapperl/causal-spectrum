"""Asset-free tests of region estimates and routing under partial views."""

from types import SimpleNamespace
import unittest

import numpy as np

from .regions import Regions


GO, BACK = ("MOVE_FORWARD",), ("MOVE_BACKWARD",)
LEFT, RIGHT, USE = ("TURN_LEFT",), ("TURN_RIGHT",), ("USE",)
QUIET, RISE = (1, 0, 0, 1, 1), (1, 2, 2, 1, 2)


def view(level=50, center=0):
    image = np.full((2, 128), level, dtype=np.int16)
    image[0].reshape(8, 16)[:, 4:12] += center
    return image


def visit(graph, x=0, y=0, angle=0, move=GO, image=None, audio=QUIET):
    pose = SimpleNamespace(x=x, y=y, heading=angle)
    return graph.update(pose, image if image is not None else view(), audio, move)


class RegionsTests(unittest.TestCase):
    def test_one_region_keeps_distinct_views_from_four_directions(self):
        g = Regions()
        image = view(25)
        pose = SimpleNamespace(x=0, y=0, heading=0)
        start = g.update(pose, image, QUIET, ())
        image[:] = 200
        self.assertEqual((pose.x, pose.y, pose.heading), (0, 0, 0))
        for h in (64, 128, 192):
            self.assertEqual(visit(g, angle=h, move=RIGHT, image=view(h)), start)
        self.assertEqual(len(g), 1)
        self.assertEqual(len(g.regions[start].views), 4)
        self.assertEqual(int(g.regions[start].views[0][0][1][0, 0]), 25)
        self.assertEqual(g.kind(start), "unknown")
        self.assertEqual(g.revisits, 0)
        visit(g, 160)
        self.assertEqual(visit(g, 12, angle=134, image=view(128)), start)
        self.assertEqual(g.revisits, 1)

    def test_shape_estimate_depends_on_distinct_travel_and_is_rotation_robust(self):
        for dx, dy in ((16, 0), (0, 16), (8, 8), (-8, 8)):
            g = Regions()
            for i in range(5):
                visit(g, i*dx, i*dy)
            self.assertEqual(g.kind(0), "corridor")
        g = Regions()
        for x, y in ((0, 0), (32, 0), (32, 32), (0, 32), (-32, 32), (-32, 0)):
            visit(g, x, y)
        self.assertEqual(g.kind(0), "room")
        for _ in range(100):
            visit(g)
        self.assertEqual(g.kind(0), "room")

    def test_return_before_the_exact_center_and_no_boundary_chatter(self):
        g = Regions()
        a = visit(g)
        b = visit(g, 80)
        self.assertNotEqual(a, b)
        self.assertEqual(visit(g, 40), b)
        self.assertEqual(visit(g, 16, angle=128), a)
        self.assertEqual(visit(g, 40), a)
        self.assertEqual(g.revisits, 1)

    def test_door_response_needs_more_than_use_or_a_flash(self):
        for move, image, sound, expected in (
                (USE, view(), RISE, "unknown"),
                (GO, view(center=60), RISE, "unknown"),
                (USE, view(180), RISE, "unknown"),
                (USE, view(center=10), QUIET, "unknown"),
                (USE, view(center=10), RISE, "doorway"),
                (USE, view(center=40), QUIET, "doorway")):
            with self.subTest(move=move, sound=sound, expected=expected):
                g = Regions()
                visit(g, move=())
                visit(g, move=move)
                visit(g, move=(), image=image, audio=sound)
                self.assertEqual(g.kind(0), expected)

    def test_beyond_center_needs_a_matching_view_and_approach(self):
        for changed, expected in ((False, 0), (True, 2)):
            g = Regions()
            visit(g, image=view(center=80))
            visit(g, 12, image=view(center=80))
            visit(g, 192, image=view(200) if changed else view(center=80))
            self.assertEqual(visit(g, 76, image=view(center=80)), expected)
        g = Regions()
        for x in (0, 8, 192):
            visit(g, x)
        self.assertEqual(visit(g, 76), 2)  # No closure from uniform walls.

    def test_plan_crosses_witnessed_links_and_can_avoid_a_loop(self):
        g = Regions()
        a = visit(g)
        b = visit(g, 160)
        c = visit(g, 320, move=USE)
        self.assertIsNone(g.plan(c, {a}))
        visit(g, move=BACK)
        other = visit(g, 0, 160, move=LEFT)
        self.assertEqual(visit(g, 320), c)
        self.assertEqual(visit(g, move=BACK), a)
        self.assertEqual(g.plan(a, {c}), (GO, c))
        self.assertEqual(g.plan(a, {c}, {b}), (LEFT, c))
        self.assertIsNone(g.plan(a, {c}, {b, other}))
        self.assertIsNone(g.plan(a, {a}))
        self.assertEqual(g.edges[a][b, GO], 1)

    def test_orient_before_using_a_learned_departure(self):
        g = Regions()
        a = visit(g)
        b = visit(g, 160)
        visit(g, angle=64, move=BACK)
        self.assertEqual(g.plan(a, {b}), (LEFT, b))
        visit(g, angle=192, move=LEFT)
        self.assertEqual(g.plan(a, {b}), (RIGHT, b))
        visit(g, angle=254, move=RIGHT)
        self.assertEqual(g.plan(a, {b}), (GO, b))


if __name__ == "__main__":
    unittest.main()
