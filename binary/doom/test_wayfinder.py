"""Experiment 143 control decisions from synthetic RGB, PCM and button histories."""

import json
import unittest

from binary.doom import stream
from binary.doom.atlas import Atlas
from binary.doom.experience import Experience, context
from binary.doom.features import Encoder
from binary.doom.guide143 import Guide, WINDOW
from binary.doom.model import Controller, FIRE, GO, LEFT, Model, RIGHT, USE, caption
from binary.doom.navigation import Route, descriptor
from binary.doom.test_model import OPTIONS, observation, step


def view(level):
    rgb, pcm = observation(level)
    rgb[:160, :160] -= 10
    rgb[:160, 160:] += 10
    return rgb, pcm


def player(levels, moves=None, **kwargs):
    model = Model.fit([[step(action=GO), step(action=USE, status="exit")]], OPTIONS)
    n = len(levels)
    model.route = Route([descriptor(view(x)[0]) for x in levels], moves or [FIRE]*n)
    model.lessons = Experience()
    model.atlas = Atlas()
    model.guide = Guide(poses=[(0, i*16, 0) for i in range(n)], zones=[0]*n,
                        kinds=["corridor"], sounds=[(1, 0, 0, 1, 1)]*n, **kwargs)
    return model


class WayfinderTests(unittest.TestCase):
    def decide(self, agent, level, previous):
        action, trace = agent.choose(view(level), previous)
        self.assertTrue(caption(action, trace))
        self.assertEqual(json.loads(stream.encode(trace))["policy"], trace["policy"])
        return action, trace

    def test_initial_turn_corrected_without_consuming_first_command(self):
        agent = Controller(player([40, 50]), OPTIONS, 1)
        agent.observe(view(40), ())
        action, log = self.decide(agent, 80, RIGHT)
        self.assertEqual((action, log["navigation"]), (LEFT, "orient"))
        self.assertTrue(log["changed_by_map"])
        action, log = self.decide(agent, 40, action)
        self.assertEqual((action, log["policy"], log["route_step"]), (FIRE, "reference", 0))

    def test_gate_requires_support_and_preserves_the_exact_demonstration(self):
        model = player([40, 50], fork=0, plan=[USE])
        obs = view(42)
        features = context(descriptor(obs[0]), Encoder().push(*obs, ()))
        for seed in range(3):
            model.guide.gate.add(seed, features, False, True)
        action, log = self.decide(Controller(model, OPTIONS, 1), 42, ())
        self.assertFalse(log["gate"]["allow"])
        self.assertEqual(action, FIRE)
        model.guide.gate.add(3, features, False, True)
        frozen = stream.encode(model.to_dict())
        loaded = Model.from_dict(json.loads(frozen))
        action, log = self.decide(Controller(loaded, OPTIONS, 1), 42, ())
        self.assertTrue(log["gate"]["allow"])
        self.assertEqual((action, log["policy"]), (USE, "intervention"))
        action, log = self.decide(Controller(loaded, OPTIONS, 1), 40, ())
        self.assertTrue(log["gate"]["allow"])
        self.assertEqual((action, log["policy"]), (FIRE, "reference"))
        self.assertEqual(stream.encode(loaded.to_dict()), frozen)

    def test_ambiguity_preserves_prior_then_projection_and_sustained_rejoin(self):
        landmarks = [75, 100, 125, 155]
        model = player([40]*80 + landmarks, [FIRE]*83 + [USE])
        agent = Controller(model, OPTIONS, 1)
        action, log = self.decide(agent, 40, ())
        self.assertGreater(len(log["hypotheses"]), 1)
        self.assertFalse(log["confident"])
        self.assertEqual((action, log["policy"]), (FIRE, "reference"))
        for _ in range(2*WINDOW-3):
            action, log = self.decide(agent, 235, action)
            self.assertEqual((action, log["policy"]), (FIRE, "reference"))
        action, log = self.decide(agent, 235, action)
        self.assertEqual((action, log["navigation"]), (RIGHT, "projection"))
        self.assertTrue(log["changed_by_map"])
        for level in landmarks[:-1]:
            action, log = self.decide(agent, level, action)
            self.assertNotEqual(log["policy"], "rejoin")
        action, log = self.decide(agent, landmarks[-1], action)
        self.assertEqual((action, log["policy"], log["route_step"]), (USE, "rejoin", 83))
        self.assertEqual(log["search_steps"], 0)
        self.assertTrue(log["confident"])
        self.assertTrue(log["changed_by_map"])

    def test_observed_return_edge_controls_first_graph_step(self):
        back = ("MOVE_BACKWARD",)
        crossings = [GO]*6 + [back]*6 + [GO]*6
        agent = Controller(player([40]*80, crossings + [FIRE]*(80-len(crossings))), OPTIONS, 1)
        action, log = self.decide(agent, 40, ())
        # Make motion visible while walking out, returning and leaving again.
        for i, previous in enumerate(crossings):
            self.assertEqual(action, previous)
            rgb, pcm = view(215)
            rgb[:160, :100] = 165 if i % 2 else 245
            action, log = agent.choose((rgb, pcm), action)
        for _ in range(2*WINDOW):
            if log["policy"] != "reference":
                break
            action, log = self.decide(agent, 220, action)
        self.assertEqual((action, log["navigation"]), (back, "graph"))
        self.assertTrue(log["changed_by_map"])
        self.assertEqual(log["spatial"]["goal"], 0)
        self.assertNotEqual(log["spatial"]["node"], 0)

    def test_rejoin_does_not_resume_an_interrupted_change(self):
        landmarks = [75, 100, 125, 155]
        model = player([40]*80 + landmarks, fork=0, plan=[USE]*84)
        obs = view(42)
        features = context(descriptor(obs[0]), Encoder().push(*obs, ()))
        for seed in range(4):
            model.guide.gate.add(seed, features, False, True)
        agent = Controller(model, OPTIONS, 1)
        action, log = self.decide(agent, 42, ())
        self.assertEqual((action, log["policy"]), (USE, "intervention"))
        for level in [235]*(2*WINDOW) + landmarks:
            action, log = self.decide(agent, level, action)
        self.assertEqual((action, log["policy"]), (FIRE, "rejoin"))


if __name__ == "__main__":
    unittest.main()
