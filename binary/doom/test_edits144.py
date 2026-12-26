"""Bounded correction checks with synthetic controls only."""

import unittest

from .edits144 import proposals


GO, USE = ("MOVE_FORWARD",), ("USE",)
PLAN = (GO, ("MOVE_RIGHT", "TURN_LEFT"), ("MOVE_BACKWARD",), ("ATTACK",), ())*108 + (GO, GO, (), USE)


class EditTests(unittest.TestCase):
    def test_early_edits_preserve_prefix_and_exit(self):
        for at in (128, 192, 256, 320, 384, 448, 496, 528):
            options = proposals(PLAN, at, 16, 7)
            self.assertEqual(len(set(options)), 16)
            for child in options:
                self.assertIsInstance(child, tuple)
                self.assertEqual(child[:at], PLAN[:at])
                self.assertNotEqual(child[at:at+4], PLAN[at:at+4])
                self.assertEqual(child[-1], USE)
                self.assertLessEqual(len(child), 640)
                for keys in child[at:at+10]:
                    self.assertEqual(keys, tuple(sorted(set(keys))))
                    for a, b in (("MOVE_LEFT", "MOVE_RIGHT"), ("TURN_LEFT", "TURN_RIGHT"),
                                 ("MOVE_FORWARD", "MOVE_BACKWARD")):
                        self.assertFalse({a, b} <= set(keys))

    def test_sustained_walk_still_gets_alternative_timing_and_motion(self):
        plan = (GO,)*543 + (USE,)
        children = proposals(plan, 256, 16, 23)
        self.assertTrue(min(map(len, children)) < 544 < max(map(len, children)))
        buttons = set().union(*(child[256] for child in children))
        self.assertTrue({"MOVE_LEFT", "MOVE_RIGHT", "USE", "SPEED", "ATTACK"} <= buttons)

    def test_post_route_trials_release_and_repress_use(self):
        choices = proposals(PLAN, 544, 16, 8)
        self.assertEqual(len(set(choices)), 16)
        self.assertTrue({GO, ("MOVE_LEFT",), ("MOVE_RIGHT",), ("MOVE_BACKWARD",),
                         ("TURN_LEFT",), ("TURN_RIGHT",)} <= {child[544] for child in choices})
        for child in choices:
            self.assertEqual(child[:544], PLAN)
            self.assertEqual(len(child), 640)
            for i, move in enumerate(child[544:]):
                self.assertEqual(move, tuple(sorted(set(move))))
                self.assertEqual("USE" in move, bool(i % 2))

    def test_parent_refinement_is_repeatable_and_novel(self):
        for at in (320, 544):
            parents = proposals(PLAN, at, 4, 12)
            children = proposals(PLAN, at, 16, 33, parents)
            self.assertEqual(children, proposals(PLAN, at, 16, 33, parents))
            self.assertNotEqual(children, proposals(PLAN, at, 16, 33))
            self.assertTrue(set(children).isdisjoint(parents))
            self.assertEqual(len(set(children)), 16)
            self.assertTrue(all(c[:at] == PLAN[:at] for c in children))

    def test_invalid_forks_and_unrelated_parents(self):
        for at in (-1, 545):
            with self.assertRaises(ValueError):
                proposals(PLAN, at, 1, 7)
        with self.assertRaises(ValueError):
            proposals(PLAN, 528, 2, 15, parents=[((),) + PLAN[1:]])


if __name__ == "__main__":
    unittest.main()
