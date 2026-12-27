"""Arithmetic and interface contracts. These fixtures do not simulate or score Doom."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import stream
from .engine import RGB_SHAPE, PCM_SHAPE
from .spectrum_navigate import Dynamics, Navigator, history, read

F = ("MOVE_FORWARD",)
L = ("TURN_LEFT",)
USE = ("USE",)


def point(n):
    return (n,)*35+(0, 0, 128, 128, 0)


class NavigationTests(unittest.TestCase):
    def test_action_equivalence_changes_button_and_history_splits_later(self):
        x, y, z = point(32), point(128), point(220)
        rows = [[(x, F, "playing"), (z, USE, "death")], [(x, L, "cut")],
                [(y, F, "playing"), (z, USE, "exit")], [(y, L, "cut")]]
        dynamics = Dynamics(rows)
        self.assertEqual(dynamics.audit()["multi_action_merges"], 1)
        self.assertEqual(dynamics.audit()["past_witnesses"], 1)
        self.assertEqual(Navigator(dynamics, False).decide(x)[0], L)
        chosen, event = Navigator(dynamics).decide(x)
        self.assertEqual(chosen, F)
        self.assertTrue(event["changed"])
        # This demonstrates the risk of transferring longer continuation values.
        # A difference at the measured one-step horizon must revoke the transfer.
        rows[-1] = [(y, L, "timeout")]
        refined = Dynamics(rows)
        self.assertEqual(refined.audit()["multi_action_merges"], 0)
        self.assertEqual(Navigator(refined).decide(x)[0], L)

    def test_different_menus_and_unknown_controls_remain_distinct(self):
        x, y = point(32), point(128)
        model = Dynamics([[(x, F, "exit")], [(y, F, "exit")], [(y, L, "exit")]])
        h = history(x, None, (), True)
        self.assertIsNone(model.row(h, L))
        self.assertNotEqual(model.group(h), model.group(history(y, None, (), True)))
        self.assertIsNone(Navigator(model).decide(point(230))[0])

    def test_no_trace_pointer_and_no_repeating_a_contradicted_action(self):
        x = point(32)
        model = Dynamics([[(x, F, "exit")], [(x, L, "timeout")]])
        player = Navigator(model)
        for _ in range(3):
            self.assertEqual(player.decide(x)[0], F)
        action, event = player.decide(x)
        self.assertEqual(action, L)
        self.assertTrue(event["unexpected"])
        self.assertEqual(event["vetoes"], 1)
        self.assertEqual(Navigator(model).decide(x)[0], F)
        self.assertIsNone(Navigator(Dynamics([[(x, F, "death")]])).decide(x)[0])

    def test_sorting_and_episode_boundaries(self):
        x, y = point(32), point(128)
        episodes = [[(x, F, "playing"), (y, USE, "exit")], [(x, L, "cut")]]
        a, b = Dynamics(episodes), Dynamics(episodes[::-1])
        self.assertEqual(Navigator(a).decide(x), Navigator(b).decide(x))
        self.assertEqual(a.audit(), b.audit())
        with self.assertRaises(ValueError):
            Dynamics([[(x, F, "playing")]])

    def test_native_packet_reader_and_sensor_only_call(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"input.av.gz"
            obs = np.zeros(RGB_SHAPE, dtype=np.uint8), np.zeros(PCM_SHAPE, dtype=np.int16)
            with stream.recording(path, dict(map="E1M1", seed=11, skill=1, wad_sha256="a"*64)) as add:
                add(0, obs, F, "cut")
            rows, missing = read(path, "a"*64, 1, [12])
            self.assertFalse(missing)
            model = Dynamics([rows])
            self.assertEqual(Navigator(model).choose(obs)[0], F)
            for digest, skill, seeds in (("b"*64, 1, []), ("a"*64, 2, []), ("a"*64, 1, [11])):
                with self.assertRaises(ValueError):
                    read(path, digest, skill, seeds)


if __name__ == "__main__":
    unittest.main()
