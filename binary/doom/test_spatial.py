"""Synthetic landmark sequences with fixed poses, independent of the simulator."""

import unittest

import numpy as np

from .model import GO, LEFT, RIGHT, USE
from .spatial import MentalMap


class Pose:
    """Supply deterministic odometry and record actual corrections."""

    def __init__(self):
        self.snaps = []

    def update(self, pose, previous):
        self.x, self.y, self.heading = pose

    def correct(self, x, y, heading):
        self.snaps.append((x, y, heading))
        self.x, self.y, self.heading = x, y, heading


def visit(world, x, move=GO, *, level=90, heading=0, textured=True,
          audio=(1, 0, 0, 1, 1), index=None, verified=False):
    image = np.full((2, 128), level, dtype=np.int16)
    if textured:
        image[0, ::2] += 24
    world.update((x, 0, heading), image, audio, move, index, verified)
    return world.node


def new_map():
    world = MentalMap()
    world.pose = Pose()
    return world


class SpatialTests(unittest.TestCase):
    def test_closure_requires_matching_approach_texture_and_nearby_pose(self):
        for case in ("return", "other approach", "blank wall", "wrong heading", "far away"):
            with self.subTest(case=case):
                world = new_map()
                textured = case != "blank wall"
                visit(world, -128, (), level=20)
                original = visit(world, 0, heading=252, textured=textured)
                for i in range(10):
                    visit(world, 256 + 64*i)
                visit(world, -128, level=190 if case == "other approach" else 20)
                # Heading wraps at 256. The second pose has drifted in x.
                current = visit(world, 72 if case == "far away" else 36,
                                heading=30 if case == "wrong heading" else 2,
                                textured=textured)
                closed = case == "return"
                self.assertEqual(current == original, closed)
                self.assertEqual(world.loop, closed)
                self.assertEqual(world.closures, int(closed))
                self.assertEqual(world.pose.snaps, [(0, 0, 252)] if closed else [])

    def test_multihop_uses_first_observed_button_and_verified_progress(self):
        world = new_map()
        root = visit(world, 0, ())
        door = visit(world, 128, GO)
        goal = visit(world, 256, USE, index=90, verified=True)
        self.assertIsNone(world.plan())  # No implicit reverse edges.
        visit(world, 0, LEFT)
        other = visit(world, -128, RIGHT, index=20, verified=True)
        decoy = visit(world, -256, GO, index=500, verified=False)
        self.assertEqual(visit(world, 0, LEFT), root)
        self.assertEqual(world.places[decoy].progress, -1)
        self.assertEqual((world.plan(), world.goal), (GO, goal))
        self.assertEqual((world.plan(avoid={door}), world.goal), (RIGHT, other))
        self.assertIsNone(world.plan(avoid={door, other}))
        self.assertEqual(world.goal, -1)

    def test_two_buttons_to_same_destination_favor_stronger_support(self):
        world = new_map()
        root = visit(world, 0, ())
        for move in (GO, USE, USE):
            door = visit(world, 128, move, index=20, verified=True)
            self.assertEqual(visit(world, 0, LEFT), root)
        self.assertEqual(world.edges[root], {(door, GO): 1, (door, USE): 2})
        self.assertEqual((world.plan(), world.goal), (USE, door))

    def test_six_and_twenty_step_loops_in_either_identity_space(self):
        # A repeated route may look new to odometry. Conversely a physical
        # loop may never have matched a reference frame.
        for width in (6, 20):
            for repeated in ("physical", "route", "neither"):
                with self.subTest(width=width, repeated=repeated):
                    world = new_map()
                    for i in range(2*width):
                        x = i % width if repeated == "physical" else i
                        index = i % width if repeated == "route" else None
                        if repeated == "neither":
                            index = i
                        visit(world, 128*x, index=index, verified=index is not None)
                        if i < width:
                            self.assertFalse(world.cycling())
                    self.assertEqual(world.cycling(), repeated != "neither")

    def test_escape_avoids_recent_first_hops_and_honors_cooldown(self):
        world = new_map()
        visit(world, 0, ())
        unused = visit(world, -128, RIGHT, index=5, verified=True)
        for i in range(25):
            visit(world, 128*(i % 6), GO, index=30+i % 6, verified=True)
        self.assertTrue(world.cycling())
        self.assertEqual(world.plan(), GO)
        self.assertEqual((world.escape(), world.goal), (RIGHT, unused))
        self.assertFalse(world.cycling())
        for i in range(1, 25):
            visit(world, 128*(i % 6), GO)
            self.assertEqual(world.cycling(), i == 24)

    def test_same_view_splits_only_after_repeated_conflicting_outcomes(self):
        for cue in ("image", "sound"):
            with self.subTest(cue=cue):
                world = new_map()

                def passage(side):
                    approach = visit(world, side*128)
                    place = visit(world, 0)
                    changed = side == 1
                    level = 180 if changed and cue == "image" else 40
                    sound = (1, 0, 2, 2, 2) if changed and cue == "sound" else (1, 1, 0, 0, 0)
                    successor = visit(world, 256, USE, level=level, audio=sound)
                    return approach, place, successor

                a, original, first = passage(-1)
                b, alias, second = passage(1)
                self.assertEqual(alias, original)
                self.assertEqual(passage(-1)[1], original)
                self.assertEqual(world.splits, 0)
                passage(1)
                self.assertEqual(world.splits, 1)
                variant = world.variants[original, (b, GO)]
                self.assertNotEqual(variant, original)
                # The split must move both earlier traversals, including the
                # one that triggered the split, before another visit.
                self.assertEqual(world.edges[a], {(original, GO): 2})
                self.assertEqual(world.edges[b], {(variant, GO): 2})
                self.assertEqual(world.edges[original], {(first, USE): 2})
                self.assertEqual(world.edges[variant], {(second, USE): 2})
                self.assertEqual(passage(-1)[1], original)
                self.assertEqual(passage(1)[1], variant)
                self.assertEqual(world.splits, 1)
                self.assertEqual(world.places[variant].x, world.places[original].x)

    def test_different_actions_or_unstable_outcomes_do_not_force_a_split(self):
        for same_action in (False, True):
            with self.subTest(same_action=same_action):
                world = new_map()
                for i in range(4):
                    visit(world, -128)
                    visit(world, 0)
                    visit(world, 256, USE, level=40)
                    visit(world, 128)
                    visit(world, 0)
                    # The same action never has two consistent contradictory
                    # outcomes on this approach. A different action can.
                    level = 40 if same_action and i % 2 else 180
                    visit(world, 384, USE if same_action else GO, level=level)
                self.assertEqual(world.splits, 0)


if __name__ == "__main__":
    unittest.main()
