"""Synthetic paired outcomes and checkpoint checks for Hangar 144."""

import json
import unittest

from . import stream
from .arena144 import CHAMPION, LIMIT, STRIDE, Result
from .landmarks144 import RouteMap, context
from .reflex144 import Change, Reflex, allowed, assess, features, outcome, pad, paired


FORK = 2*STRIDE
GO, USE = ("MOVE_FORWARD",), ("USE",)
ROUTE = (GO,)*(CHAMPION-1) + (USE,)
EARLY = pad(ROUTE[:FORK] + ((),) + ROUTE[FORK+1:])
TAIL = pad(ROUTE + (GO, USE))
GOOD = [(10+4*i,)*40 for i in range(CHAMPION//STRIDE)]
STRAY = [(230,)*40]*(len(GOOD)+1)


def result(seed, exit_at=None, views=STRAY):
    steps = exit_at or LIMIT
    trail = list(views[:min(CHAMPION, steps-1)//STRIDE+1])
    prefixes = [f"{seed}-{i}" for i in range(len(trail))]
    return Result(seed, "exit" if exit_at else "cut", steps, trail, -1,
                  bool(exit_at and exit_at <= CHAMPION), f"{seed}-{steps}", prefixes)


class ReflexTests(unittest.TestCase):
    def setUp(self):
        self.chart = RouteMap.fit([(GOOD, True), (STRAY, False)])
        self.pairs = [(result(i), result(i, 544)) for i in (11, 12)]
        self.change = Change.fit(self.chart, FORK, EARLY, self.pairs)
        self.trail = STRAY[:3]

    def test_check_seed_history_and_duplicate_votes(self):
        (base, alt), (_, other) = self.pairs
        with self.assertRaises(ValueError):
            paired(base, other, FORK)
        with self.assertRaises(ValueError):
            Change.fit(self.chart, FORK, EARLY, self.pairs + [(base, alt)])
        alt.prefixes[FORK//STRIDE] = "different-clock-audio-or-image"
        with self.assertRaises(RuntimeError):
            Change.fit(self.chart, FORK, EARLY, [(base, alt)])
        alt.prefixes.clear()
        with self.assertRaises(RuntimeError):
            paired(base, alt, FORK)

    def test_finished_before_fork_cannot_vote(self):
        a, b = result(1, CHAMPION), result(1, CHAMPION)
        self.assertFalse(paired(a, b, CHAMPION))
        self.assertIsNone(Change.fit(self.chart, CHAMPION, TAIL, [(a, b)]))
        b.digest = "different-ending"
        with self.assertRaises(RuntimeError):
            paired(a, b, CHAMPION)

    def test_use_only_the_prefix_and_abstain_on_unfamiliar_views(self):
        base, alt = self.pairs[0]
        base.trail[3:] = GOOD[3:]
        alt.prefixes[3] = "diverged-after-fork"
        fit = Change.fit(self.chart, FORK, EARLY, self.pairs)
        self.assertEqual(fit.cases, self.change.cases)
        self.assertEqual(fit.cases[0][0], context(self.trail))
        agent = Reflex(ROUTE, self.chart, [fit])
        self.assertIsNone(agent.inspect(self.trail[:2], STRIDE))
        self.assertEqual(agent.choose(self.trail, FORK), (FORK, EARLY))
        self.assertEqual(agent.inspect(GOOD[:3], FORK)["support"], 0)
        self.assertIsNone(agent.choose(GOOD[:3], FORK))
        with self.assertRaises(ValueError):
            agent.choose(STRAY[:4], FORK)

    def test_confidence_distance_and_all_ties_at_the_cutoff(self):
        # Visual cost 62 is near the boundary. A confidence mismatch adds 5.
        case = ((0,)*120, 80, 0, 8, 0, 3)
        change = Change(FORK, EARLY, [case]*17)
        view = (31,)*120
        vote = change.vote((view, 80, 0, 8, 0))
        self.assertEqual(vote["support"], 17)
        self.assertEqual(change.vote((view, 80, 0, 8, 1))["support"], 0)
        self.assertTrue(allowed(vote, 80, 17))
        self.assertFalse(allowed(vote, 81, 2))
        self.assertFalse(allowed(vote, 80, 18))

    def test_two_late_gains_cannot_pay_for_one_lost_on_time_exit(self):
        self.assertEqual([outcome(result(0, t)) for t in (544, 545, 640, None)], [3, 1, 1, 0])
        pairs = [(result(1), result(1, 640)), (result(2), result(2, 545)),
                 (result(3, 544), result(3)), (result(4), result(4))]
        change = Change.fit(self.chart, FORK, EARLY, pairs)
        vote = change.vote(features(self.chart, self.trail))
        self.assertEqual((vote["support"], vote["gains"], vote["losses"], vote["net"]),
                         (4, 2, 1, -1))
        self.assertFalse(allowed(vote, 65, 2))

    def test_live_end_view_can_choose_recovery_after_the_last_regular_landmark(self):
        end = GOOD + [(250,)*40]
        pairs = [(result(i, None, end), result(i, 546, end)) for i in (21, 22)]
        tail = Change.fit(self.chart, CHAMPION, TAIL, pairs)
        agent = Reflex(ROUTE, self.chart, [tail])
        self.assertEqual(assess(self.chart, GOOD)["risk"], 0)
        self.assertEqual(assess(self.chart, end)["risk"], 100)
        self.assertEqual(assess(self.chart, end)["place"], len(GOOD)-1)
        self.assertEqual(agent.choose(end, CHAMPION), (CHAMPION, TAIL))
        self.assertIsNone(agent.choose(GOOD + [(0,)*40], CHAMPION))
        self.assertEqual(TAIL[:CHAMPION], ROUTE)
        self.assertEqual(len(TAIL), LIMIT)

    def test_reject_invalid_plans_or_overlapping_choices(self):
        for plan in ((), (GO,)*(LIMIT+1)):
            with self.assertRaises(ValueError):
                pad(plan)
        with self.assertRaises(ValueError):
            Reflex(ROUTE, self.chart, [self.change, self.change])
        bad = Change(FORK, ((),) + EARLY[1:], self.change.cases)
        with self.assertRaises(ValueError):
            Reflex(ROUTE, self.chart, [bad])
        with self.assertRaises(ValueError):
            Change(FORK+1, EARLY, self.change.cases)

    def test_checkpoint_preserves_controls_support_and_confidence(self):
        agent = Reflex(ROUTE, self.chart, [self.change], threshold=90, support=2)
        before = stream.encode(agent.to_dict())
        data = json.loads(before)
        other = Reflex.from_dict(data)
        self.assertEqual(other.choose(self.trail, FORK), (FORK, EARLY))
        self.assertEqual(other.inspect(self.trail, FORK), agent.inspect(self.trail, FORK))
        self.assertEqual(stream.encode(other.to_dict()), before)
        with self.assertRaises(ValueError):
            Reflex.from_dict(dict(data, format="hangar-5"))


if __name__ == "__main__":
    unittest.main()
