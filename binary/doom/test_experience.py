"""Synthetic, engine-free checks for the 141 training memory and frozen player."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import stream
from .experience import Experience, HORIZON, context, family
from .features import Encoder
from .model import Controller, FIRE, GO, LEFT, Model, USE, WALK_FIRE, caption
from .navigation import Route, descriptor
from .test_model import OPTIONS, observation, step


CALM = (0, 0, 0)
ALERT = (1, 1, 1)


def first_sample(obs):
    row = Encoder(**OPTIONS).push(*obs, ())
    return context(descriptor(obs[0]), row)


class ExperienceTests(unittest.TestCase):
    def test_signed_pairs_are_local_and_losing_trials_count(self):
        lessons = Experience()
        sample = first_sample(observation(30))
        plan = (WALK_FIRE, FIRE)
        lessons.contrast(4, sample, plan, -18)
        lessons.contrast(5, sample, plan, 200)
        lessons.contrast(4, first_sample(observation(180)), plan, 200)
        self.assertIsNone(lessons.intervention(4, sample))
        lessons.contrast(4, sample, plan, 18)
        self.assertIsNone(lessons.intervention(4, sample))
        lessons.contrast(4, sample, plan, 24)
        lessons.contrast(4, sample, (LEFT,), -30)
        # Three exact pairs contribute weight 16 each, plus 8 prior weight.
        self.assertEqual(lessons.intervention(4, sample), (plan, 24 * 16 // 56, 3))
        self.assertIsNone(lessons.intervention(3, sample))

    def test_death_horizon_and_censored_tails(self):
        steps = [(CALM, GO, None)] + [(ALERT, FIRE, None)] * HORIZON
        for ending in ("death", "exit", "cut", "ambiguous", "timeout"):
            with self.subTest(ending=ending):
                lessons = Experience()
                lessons.finish(steps, ending)
                self.assertEqual(lessons.risks[CALM, family(GO)], [0, 1])
                tail = lessons.risks.get((ALERT, family(FIRE)))
                if ending == "death":
                    self.assertEqual(tail, [HORIZON, HORIZON])
                elif ending == "exit":
                    self.assertEqual(tail, [0, HORIZON])
                else:
                    self.assertIsNone(tail)

    def test_only_finished_wins_teach_recall_and_refresh_the_index(self):
        lessons = Experience()
        first, second = (first_sample(observation(x)) for x in (20, 200))
        with self.assertRaises(ValueError):
            lessons.finish([(CALM, LEFT, first)], "playing")
        self.assertEqual(lessons.episodes, 0)
        for ending in ("death", "cut", "timeout", "ambiguous"):
            lessons.finish([(CALM, LEFT, first)], ending)
        self.assertIsNone(lessons.recall(first))
        lessons.finish([(CALM, GO, None), (CALM, FIRE, first)], "exit")
        self.assertEqual(lessons.recall(first), FIRE)
        self.assertIsNone(lessons.recall(second))
        lessons.finish([(CALM, USE, second)], "exit")
        self.assertEqual(lessons.recall(second), USE)
        self.assertEqual(len(lessons.wins), 2)


class AdaptiveControllerTests(unittest.TestCase):
    def setUp(self):
        self.views = [observation(level) for level in (20, 90, 160, 225)]
        rows = [step(str(i)) for i in range(3)] + [step("3", USE, "exit")]
        self.model = Model.fit([rows], OPTIONS)
        self.model.route = Route([descriptor(rgb) for rgb, _ in self.views],
                                 [s.action for s in rows])
        self.model.lessons = self.lessons = Experience()
        self.views[0] = observation(22)  # Small departure from the stored start.

    def test_exact_route_preserves_demo_even_with_a_supported_alternative(self):
        exact = observation(20)
        sample = first_sample(exact)
        self.lessons.contrast(0, sample, (LEFT,), 24)
        self.assertIsNotNone(self.lessons.intervention(0, sample))
        move, trace = Controller(self.model, OPTIONS, 1).choose(exact, ())
        self.assertEqual((move, trace["policy"]), (GO, "route"))

    def test_checkpoint_replays_plan_and_off_route_memory_without_learning(self):
        start = first_sample(self.views[0])
        away = observation(55)
        self.lessons.contrast(0, start, (WALK_FIRE, FIRE), 24)
        self.lessons.contrast(0, start, (LEFT,), -12)
        self.lessons.finish([(CALM, LEFT, first_sample(away))], "exit")
        self.lessons.finish([(ALERT, GO, None)], "death")
        frozen = stream.encode(self.model.to_dict())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            stream.save(path, self.model.to_dict())
            loaded = Model.from_dict(stream.load(path))
        self.assertEqual(loaded.to_dict()["format"], "hangar-3")
        original = Controller(self.model, OPTIONS, 1)
        restored = Controller(loaded, OPTIONS, 1)
        previous = ()
        expected = [(WALK_FIRE, "intervention"), (FIRE, "intervention"),
                    (GO, "route"), (USE, "route")]
        for obs, decision in zip(self.views, expected, strict=True):
            actual = restored.choose(obs, previous)
            self.assertEqual(actual, original.choose(obs, previous))
            move, trace = actual
            self.assertEqual((move, trace["policy"]), decision)
            self.assertEqual(trace["prediction"], "hit" if previous else "none")
            self.assertIn(move[0], caption(move, trace))
            previous = move
        self.assertEqual(trace["expected"], "exit")
        other = Controller(loaded, OPTIONS, 2)
        move, trace = other.choose(away, ())
        self.assertEqual((move, trace["policy"], trace["match"]), (LEFT, "experience", None))
        self.assertEqual(stream.encode(loaded.to_dict()), frozen)
        self.assertEqual(stream.encode(self.model.to_dict()), frozen)
        loaded.route = None
        with self.assertRaises(ValueError):
            loaded.to_dict()

    def test_advance_cancels_stale_plan_and_only_checks_executed_buttons(self):
        self.lessons.contrast(0, first_sample(self.views[0]), (FIRE, LEFT), 24)
        player = Controller(self.model, OPTIONS, 1)
        move, _ = player.choose(self.views[0], ())
        self.assertEqual(move, FIRE)
        move, trace = player.choose(self.views[2], move)
        self.assertEqual((trace["prediction"], trace["match"]), ("hit", 2))
        self.assertEqual((trace["policy"], move), ("route", GO))
        other = Controller(self.model, OPTIONS, 1)
        other.choose(self.views[0], ())
        # The demo's GO was executed instead of the requested FIRE.
        move, trace = other.choose(self.views[1], GO)
        self.assertEqual(trace["prediction"], "none")
        self.assertEqual((move, trace["policy"]), (GO, "route"))
        self.assertFalse(other.navigator.failures)

    def test_supported_warning_uses_live_sound_flash_and_motion_and_spares_use(self):
        for _ in range(5):
            self.lessons.finish([(ALERT, GO, None), (ALERT, USE, None)], "death")
        for _ in range(4):
            self.lessons.finish([(ALERT, FIRE, None)], "exit")
        self.assertIsNone(self.lessons.safer(ALERT, GO))
        self.lessons.finish([(ALERT, FIRE, None)], "exit")
        # Same luminance as the second stored frame with a strong change in red.
        flash = observation(90, 2048)
        flash[0][:] = (162, 66, 66)
        for audio in (True, False):
            player = Controller(self.model, dict(OPTIONS, audio=audio), 1)
            move, _ = player.choose(self.views[0], ())
            move, trace = player.choose(flash, move)
            self.assertEqual(player.navigator.key, (1, int(audio), 1))
            if audio:
                self.assertEqual((move, trace["policy"]), (FIRE, "survival"))
                self.assertLess(trace["risk"], trace["prior_risk"])
            else:
                self.assertEqual((move, trace["policy"]), (GO, "route"))
            move, trace = player.choose(observation(160, 2048), move)
            self.assertEqual(trace["prediction"], "hit")
            move, trace = player.choose(observation(225, 2048), move)
            self.assertEqual((move, trace["expected"]), (USE, "exit"))

    def test_no_visual_memory_for_ablated_or_imitation_controls(self):
        self.lessons.contrast(0, first_sample(self.views[0]), (LEFT,), 24)
        for options, mode in ((dict(OPTIONS, vision="none"), "model"),
                              (dict(OPTIONS, vision="flat"), "model"),
                              (dict(OPTIONS, slow=False), "model"),
                              (OPTIONS, "imitate")):
            player = Controller(self.model, options, 1, mode)
            self.assertIsNone(player.navigator)
            _, trace = player.choose(self.views[0], ())
            self.assertIn(trace["policy"], ("forecast", "imitate"))


if __name__ == "__main__":
    unittest.main()
