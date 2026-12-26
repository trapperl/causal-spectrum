"""Paired controls, conservative intervention and frozen checkpoint tests."""

import json
import unittest

from .experience import context
from .features import Encoder
from .gate143 import Gate
from .navigation import descriptor
from .test_model import observation


def sample(level=60, volume=0):
    rgb, pcm = observation(level, volume)
    row = Encoder().push(rgb, pcm, ())
    return context(descriptor(rgb), row)


class GateTests(unittest.TestCase):
    def test_lucky_change_and_tied_games_do_not_buy_support(self):
        gate, scene = Gate(), sample()
        self.assertFalse(gate.decide(scene)["allow"])
        for i in range(23):
            gate.add(i, scene, bool(i % 2), bool(i % 2))
        gate.add(23, scene, False, True)
        result = gate.decide(scene)
        self.assertFalse(result["allow"])
        self.assertEqual((result["support"], result["gains"], result["ties"]), (24, 1, 23))

    def test_exact_threshold_keeps_losses_and_nearest_counterexample(self):
        gate, scene = Gate(), sample()
        for i in range(3):
            gate.add(i, scene, False, True)
        self.assertFalse(gate.decide(scene)["allow"])
        gate.add(3, scene, False, True)
        self.assertTrue(gate.decide(scene)["allow"])
        gate.add(4, sample(62), True, False)
        self.assertFalse(gate.decide(scene)["allow"])
        for i in (5, 6, 7):
            gate.add(i, scene, False, True)
        # 7:1 is enough at 60, but the closest outcome at 62 protects
        # a win that the change would have lost.
        self.assertTrue(gate.decide(scene)["allow"])
        self.assertEqual(gate.decide(sample(62))["reason"], "nearest_conflict")
        self.assertFalse(gate.decide(sample(62))["allow"])

    def test_visual_motion_and_sound_distinguish_contexts(self):
        gate, scene = Gate(), sample()
        for i in range(8):
            gate.add(i, scene, False, True)
        self.assertTrue(gate.decide(scene)["allow"])
        moving = scene.copy()
        moving[128:138] = [24]*10
        for query in (sample(130), moving, sample(60, 2048)):
            with self.subTest(context=query[-15:]):
                self.assertFalse(gate.decide(query)["allow"])
                self.assertEqual(gate.decide(query)["support"], 0)

    def test_neighbor_selection_never_depends_on_seed_identity_or_order(self):
        a, b = Gate(), Gate()
        for i in range(24):
            win = i < 12
            args = (sample(60 if win else 67), not win, win)
            a.add(i, *args)
            b.add(200-i, *args)
        # A JSON round trip reverses the storage order for b.
        c = Gate.from_dict(json.loads(json.dumps(b.to_dict())))
        self.assertEqual(len(c), 24)
        for scene, expected in ((sample(60), True), (sample(67), False)):
            self.assertEqual(a.decide(scene), c.decide(scene))
            self.assertEqual(c.decide(scene)["allow"], expected)
            self.assertEqual(c.decide(scene)["support"], 12)
            json.dumps(c.decide(scene))
        self.assertEqual(b.to_dict(), c.to_dict())

    def test_bad_examples_duplicates_and_mutable_inputs(self):
        gate, scene = Gate(), sample()
        gate.add(1, scene, False, True)
        with self.assertRaises(ValueError):
            gate.add(1, scene, True, False)
        with self.assertRaises(ValueError):
            gate.add(2, scene, True, "death")
        with self.assertRaises(ValueError):
            gate.add(2, scene[:-1], True, False)
        with self.assertRaises(ValueError):
            gate.decide(scene[:-1]+[8])
        saved = gate.to_dict()
        with self.assertRaises(ValueError):
            Gate.from_dict(dict(pairs=saved["pairs"]*2))
        scene[0] = 250
        saved["pairs"][0][1][0] = 200
        self.assertEqual(gate.to_dict()["pairs"][0][1][0], 60)


if __name__ == "__main__":
    unittest.main()
