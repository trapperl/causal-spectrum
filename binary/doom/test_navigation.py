"""Counterexamples for visual aliasing, transition errors and route traps."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import stream
from .model import Controller, Model, GO, LEFT, RIGHT, USE, caption, decode
from .navigation import Route, descriptor
from .test_model import OPTIONS, observation


class RouteTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "demo.av.gz"

    def fit(self, rows, status="exit"):
        with stream.recording(self.path, dict(map="E1M1")) as append:
            for i, (obs, move) in enumerate(rows):
                append(i*4, obs, move, status if i+1 == len(rows) else "playing")
        steps = decode(self.path, OPTIONS)
        model = Model.fit([steps], OPTIONS)
        self.legacy = Model.from_dict(model.to_dict())
        model.route = Route.fit(self.path)
        self.model = Model.from_dict(model.to_dict())
        return Controller(self.model, OPTIONS, 14500001)

    def test_139_wall_alias_and_no_coarse_override(self):
        entry, panel, wall = observation(12), observation(40), observation(80)
        for col in range(0, 320, 64):
            panel[0][:96, col:col+32] = 120
        new = self.fit([(entry, GO), (panel, USE)])
        old = Controller(self.legacy, OPTIONS, 14500001)
        self.assertEqual(self.legacy.to_dict()["format"], "hangar-1")
        self.assertEqual(self.model.to_dict()["format"], "hangar-2")
        self.assertGreater(self.model.route.errors(descriptor(wall[0]))[1], 9)
        previous = before = ()
        old_uses = 0
        moves, traces = [], []
        for _ in range(100):
            before, _ = old.choose(wall, before)
            old_uses += before == USE
            previous, trace = new.choose(wall, previous)
            moves.append(previous)
            traces.append(trace)
        self.assertEqual(old_uses, 100)
        self.assertNotIn("route", {t["policy"] for t in traces})
        self.assertGreater(sum(t.get("remaining") == 0 for t in traces), 0)
        self.assertLess(moves.count(USE), 50)
        self.assertTrue(all(t["top"][0]["toward_exit"] == 0
                            for t in traces if t["policy"] == "forecast"))

    def test_context_with_identical_picture_and_different_arrivals(self):
        a, b, c = observation(10), observation(100), observation(205)
        ctrl = self.fit([(a, RIGHT), (b, GO), (c, LEFT), (b, USE)])
        # Force a history without any previous route proposal. The same frame
        # now requires different actions. Check both prior view and buttons.
        ctrl.observe(c, ())
        move, trace = ctrl.choose(b, LEFT)
        self.assertEqual((move, trace["route_step"]), (USE, 3))
        other = Controller(self.model, OPTIONS, 1)
        other.observe(a, ())
        self.assertEqual(other.choose(b, RIGHT)[0], GO)
        self.model.route = Route([descriptor(x[0]) for x in (a, b, a, b)],
                                 [RIGHT, GO, LEFT, USE])
        for action, expected in ((LEFT, USE), (RIGHT, GO)):
            ctrl = Controller(self.model, OPTIONS, 1)
            ctrl.observe(a, ())
            self.assertEqual(ctrl.choose(b, action)[0], expected)

    def test_live_after_expected_exit_drains_recovery_even_on_route(self):
        a, b = observation(10), observation(130)
        ctrl = self.fit([(a, GO), (b, USE)])
        original = stream.encode(self.model.to_dict())
        move, trace = ctrl.choose(b, ())
        self.assertEqual((move, trace["expected"]), (USE, "exit"))
        self.assertIn("recorded view", caption(move, trace))
        for remaining in (3, 2, 1, 0):
            move, trace = ctrl.choose(b if remaining == 3 else a, move)
            self.assertEqual((trace["policy"], trace["remaining"]), ("recovery", remaining))
            if remaining == 3:
                self.assertEqual((trace["prediction"], trace["misses"]), ("miss_exit", 1))
                self.assertEqual(move, ())
            else:
                self.assertEqual(trace["match"], 0)
        self.assertIn(1, ctrl.navigator.blocked)
        self.assertEqual(stream.encode(self.model.to_dict()), original)
        fresh = Controller(self.model, OPTIONS, 1)
        self.assertEqual(fresh.choose(b, ())[1]["expected"], "exit")

    def test_wrong_successor_and_unexecuted_action(self):
        a, b = observation(12), observation(190)
        ctrl = self.fit([(a, GO), (b, USE)])
        move, _ = ctrl.choose(a, ())
        _, trace = ctrl.choose(a, move)
        self.assertEqual((trace["prediction"], trace["match"]), ("miss_view", None))
        other = Controller(self.model, OPTIONS, 1)
        other.choose(a, ())
        _, trace = other.choose(b, ())
        self.assertEqual(trace["prediction"], "none")
        self.assertFalse(other.navigator.failures)

    def test_holds_release_and_last_button_survive(self):
        door, panel = observation(35), observation(180)
        rows = [(door, GO)] * 6 + [(door, USE), (door, ()), (panel, USE)]
        ctrl = self.fit(rows)
        prev = ()
        for i, (obs, expected) in enumerate(rows):
            prev, trace = ctrl.choose(obs, prev)
            self.assertEqual((trace["policy"], trace["route_step"], prev), ("route", i, expected))
        self.assertEqual(trace["expected"], "exit")

    def test_stall_and_alternating_loop_cannot_override_escape(self):
        a, b = observation(12), observation(195)
        ctrl = self.fit([(a, GO)] * 32 + [(b, USE)])
        move = ()
        for _ in range(21):
            move, trace = ctrl.choose(a, move)
        self.assertEqual((trace["policy"], trace["remaining"]), ("recovery", 6))
        for n in range(5, -1, -1):
            move, trace = ctrl.choose(b, move)
            self.assertEqual(trace["remaining"], n)
        # Two reference positions, neither an exit. A and B keep returning
        # even though the demonstration predicts C after B.
        ctrl.model.route = Route([descriptor(x[0]) for x in (a, b, observation(90))],
                                 [GO, GO, USE])
        other = Controller(self.model, OPTIONS, 7)
        move = ()
        for i in range(30):
            move, trace = other.choose((a, b)[i%2], move)
            if trace["policy"] == "recovery":
                break
        self.assertEqual(trace["policy"], "recovery")

    def test_non_exit_cannot_define_route(self):
        with stream.recording(self.path, dict(map="E1M1")) as append:
            append(0, observation(1), GO, "death")
        with self.assertRaises(ValueError):
            Route.fit(self.path)


if __name__ == "__main__":
    unittest.main()
