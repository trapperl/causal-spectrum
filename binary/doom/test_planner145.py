"""Closed-loop decisions from synthetic pre-action sensor histories only."""

from dataclasses import replace
import json
import unittest

from .arena145 import LIMIT, OFFSETS, trial
from .landmarks144 import context
from .places145 import Places
from .planner145 import Planner, fit_banks, pair, plan_with
from .test_arena144 import Game, GO, USE, adapter
from .test_arena145 import PLAN


DARK, LIGHT = (0,)*40, (255,)*40


def game(seed, plan, end=None, player=None):
    return trial(adapter(Game(end)), seed, plan, True, player)


def forecast(n, forward=True, live=True):
    """One additional late exit in n paired trials. Control for graph direction."""
    x = context([DARK])
    stay, move = (DARK, LIGHT) if forward else (LIGHT, DARK)
    rows = []
    for i in range(n):
        rows.append((x, 0, stay+(255, 0, 0)))
        rows.append((x, 1, (move if live else DARK)+(255*live, 0, 255*int(i == 0))))
    return rows


def player(rows, **kwargs):
    places = Places.fit([[DARK, DARK, DARK, LIGHT]])
    return Planner(PLAN, places, {32: (USE,)}, fit_banks({32: rows}), **kwargs)


class PlannerTests(unittest.TestCase):
    def test_two_patches_reproduce_fixed_controls_and_respect_prefixes(self):
        patches = {16: (USE,)*32, 32: ((),), 48: ((),)*16, 64: (USE,)}
        one = plan_with(PLAN, 16, patches[16])
        two = plan_with(one, 48, patches[48])
        first, second = {16: []}, {32: [], 48: [], 64: []}
        for seed in (1, 2):
            base = game(seed, PLAN)
            first[16].extend(pair(base, game(seed, one, 400), 16))
            played = game(seed, one)
            for at in second:
                edited = game(seed, plan_with(one, at, patches[at]), 400)
                second[at].extend(pair(played, edited, at))
        policy = Planner(PLAN, Places.fit([base.trail]), patches,
                         fit_banks(first), fit_banks(second))
        self.assertIsNone(policy.choose(played.trail[:3], 32, ((16, 17),)))
        self.assertIsNone(policy.choose(played.trail[:4], 48, ()))
        live = game(101, PLAN, player=policy)
        self.assertEqual(live.choices, ((16, 17), (48, 49)))
        self.assertEqual(live.digest, game(101, two).digest)
        self.assertEqual(live.prefixes[:2], game(101, PLAN).prefixes[:2])
        self.assertEqual(live.prefixes[:4], game(101, one).prefixes[:4])
        self.assertEqual(PLAN[16:48], (GO,)*32)
        self.assertEqual(len(two), LIMIT)
        self.assertEqual(live.choices, game(102, PLAN, player=policy).choices)

    def test_future_view_and_exit_are_targets_and_prefix_must_match(self):
        base = game(7, PLAN)
        early = game(7, plan_with(PLAN, 32, (USE,)), 33*4)
        (x, a, y), (h, b, z) = pair(base, early, 32)
        self.assertEqual((a, b), (0, 1))
        self.assertEqual(x, h)
        self.assertEqual(x, context(base.trail[:3]))
        self.assertEqual(y, base.trail[3]+(255, 0, 0))
        self.assertEqual(z, DARK+(0, 255, 255))
        late = game(7, PLAN, 539*4)
        self.assertEqual(pair(base, late, 538)[1][2], DARK+(0, 0, 255))
        for bad in (replace(early, seed=8), replace(early, prefixes=[]),
                    game(7, plan_with(PLAN, 16, (USE,)))):
            with self.assertRaises(RuntimeError):
                pair(base, bad, 32)

    def test_distance_to_exit_breaks_a_close_vote_in_both_directions(self):
        trail = [DARK]*3
        planner = player(forecast(14))
        vote = planner.explain(trail, 32, ())
        self.assertEqual((vote["advantage"], vote["map_vote"]), (18, 6))
        self.assertFalse(vote["would_without_map"])
        self.assertEqual(planner.choose(trail, 32, ()), (33, (USE,)))
        self.assertIsNone(player(forecast(14), use_map=False).choose(trail, 32, ()))
        other = player(forecast(10, forward=False)).explain(trail, 32, ())
        self.assertEqual((other["advantage"], other["map_vote"]), (26, -6))
        self.assertTrue(other["would_without_map"])
        self.assertFalse(other["take"])

    def test_require_live_views_support_familiarity_and_positive_effect(self):
        trail = [DARK]*3
        self.assertEqual(player(forecast(14, live=False)).explain(trail, 32, ())["map_vote"], 0)
        self.assertIsNone(player(forecast(1)).choose(trail, 32, ()))
        self.assertIsNone(player(forecast(2)).choose([LIGHT]*3, 32, ()))
        self.assertIsNone(player(forecast(4)[2:]).choose(trail, 32, ()))
        for n in (2, 4):
            with self.assertRaises(ValueError):
                player(forecast(2)).choose([DARK]*n, 32, ())

    def test_landmark_vote_uses_views_without_clock_or_seed(self):
        hist = [DARK]*3
        graph = Places.fit([hist+[LIGHT]])
        first, later = OFFSETS[2], OFFSETS[30]
        planner = Planner(PLAN, graph, {first: (USE,), later: (USE,)},
                          fit_banks({first: forecast(14), later: forecast(14)}))
        self.assertEqual(planner.explain(hist, first, ()),
                         planner.explain([LIGHT]*28+hist, later, ()))
        self.assertEqual(graph.locate(hist), graph.locate([LIGHT]*28+hist))
        self.assertEqual(set(graph.to_dict()), {"centers", "links", "observations"})

    def test_round_trip_keeps_integer_votes_and_does_not_mutate_memory(self):
        model = player(forecast(14))
        saved = json.dumps(model.to_dict(), sort_keys=True)
        restored = Planner.from_dict(json.loads(saved))
        trail = [DARK]*3
        vote = restored.explain(trail, 32, ())
        for name in ("risk", "nearest", "support", "advantage", "map_vote"):
            self.assertIs(type(vote[name]), int)
        self.assertTrue(all(type(x) is int for x in vote["keep"]+vote["change"]))
        self.assertEqual(restored.choose(trail, 32, ()), model.choose(trail, 32, ()))
        self.assertEqual(saved, json.dumps(restored.to_dict(), sort_keys=True))
        with self.assertRaises(ValueError):
            Planner.from_dict({"format": "other"})


if __name__ == "__main__":
    unittest.main()
