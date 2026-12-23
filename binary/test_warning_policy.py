"""Check discovered warning rules against scalar replay and the original pause."""
from fractions import Fraction
import unittest

import numpy as np

from revisit_alert import replay as old_replay, OFF
from warning_policy import run
from warning_world import TEST, make


AGREEMENT = dict(keys=[0, 1], table=9, length=12, misses=0)


def evaluate(w, plans):
    def ask(t, worlds, devices):
        return w['reports'][worlds, t, devices]
    return run(w['primary'], w['feedback'], ask, plans)


def reference(primary, feedback, reports, rules, hold):
    """Independently recount mature checks and retrieve raw feature bits."""
    chosen, bits, alerts = [], [], []
    release = [0]*3
    for t in range(len(primary)):
        if t < 96:
            pick = t % 3
        else:
            eligible = [j for j in range(3) if release[j] <= t] or list(range(3))
            def score(j):
                old = [u for u in range(max(0, t-159), t-15) if chosen[u] == j]
                return Fraction(3 + sum(bits[u] == feedback[u] for u in old), 4 + len(old))
            pick = max(eligible, key=score)
        chosen.append(pick)
        bits.append(reports[t][pick])
        hit = False
        if t >= 96:
            for r in rules:
                start = t+1-r['length']
                lo = start-max(r['keys'])//2
                if lo < 0 or any(d != pick for d in chosen[lo:]):
                    continue
                flags = 0
                for u in range(start, t+1):
                    row = 0
                    for key in r['keys']:
                        series = bits if key % 2 else primary
                        row = 2*row + series[u-key//2]
                    flags += (r['table'] >> row) & 1
                hit |= flags >= r['length']-r['misses']
        if hit:
            release[pick] = t+hold+1
        alerts.append(hit)
    return chosen, bits, alerts


class WarningPolicyTests(unittest.TestCase):
    def test_reproduce_original_with_and_without_alerts(self):
        alerts = 0
        for condition in TEST:
            world = make(9113, 16, 320, condition)
            old = old_replay(world, [OFF, (12, 16)])
            ids, bits, hit = evaluate(world, [([], 0), ([AGREEMENT], 16)])
            np.testing.assert_array_equal(ids, old[0])
            np.testing.assert_array_equal(bits, old[1])
            self.assertFalse(hit[0].any())
            self.assertFalse(hit[:, :, :96].any())
            alerts += int(hit[1].sum())
        self.assertGreater(alerts, 0)

    def test_scalar_noncontiguous_plan_order_lags_and_misses(self):
        world = make(3814, 4, 420, 'parity')
        a = dict(keys=[1, 2, 0], table=105, length=7, misses=2)
        b = dict(keys=[4, 1], table=13, length=5, misses=1, name='extra field')
        c = dict(keys=[3, 2, 5, 1, 0, 4], table=(1 << 64)-3, length=3, misses=0)
        plans = [([a, b, a], 5), ([c], 33), ([a], 8), ([b, c], 0), ([], 0)]
        actual = evaluate(world, plans)
        for p, (rules, hold) in enumerate(plans):
            for w in range(4):
                expected = reference(*(world[k][w].tolist() for k in
                                       ('primary', 'feedback', 'reports')), rules, hold)
                for i in range(3):
                    np.testing.assert_array_equal(actual[i][p, w], expected[i])

    def test_lag_coverage_and_all_blocked_fallback(self):
        w = dict(primary=np.zeros((1, 160), np.int8),
                 feedback=np.zeros((1, 160), np.int8),
                 reports=np.zeros((1, 160, 3), np.int8))
        lagged = dict(keys=[5], table=3, length=3, misses=0)
        chosen, _, alerts = evaluate(w, [([lagged], 30)])
        # Mature-check rates favor the repeatedly selected device, but
        # a lag of two requires five consecutive choices for each trigger.
        np.testing.assert_array_equal(np.flatnonzero(alerts[0, 0])[:3], [100, 105, 110])
        self.assertEqual(len(set(chosen[0, 0, 96:111].tolist())), 3)
        self.assertEqual(chosen[0, 0, 111], 0)

    def test_one_paid_read_and_no_future_information(self):
        w = make(2109, 5, 410)
        plans = [([AGREEMENT], 16)]
        ids, answers, alerts = evaluate(w, plans)
        w['reports'][np.arange(3) != ids[0, :, :, None]] ^= 1
        calls = []
        def ask(t, worlds, devices):
            self.assertEqual(t, len(calls))
            np.testing.assert_array_equal(worlds, np.arange(5))
            np.testing.assert_array_equal(devices, ids[0, :, t])
            calls.append(t)
            return w['reports'][worlds, t, devices]
        replay = run(w['primary'], w['feedback'], ask, plans)
        self.assertEqual(len(calls), 410)
        for a, b in zip((ids, answers, alerts), replay):
            np.testing.assert_array_equal(a, b)
        w['feedback'][:, 148:] ^= 1
        delayed = evaluate(w, plans)
        for a, b in zip(replay, delayed):
            np.testing.assert_array_equal(a[:, :, :164], b[:, :, :164])
        w['primary'][:, 121:] ^= 1
        w['reports'][:, 121:] ^= 1
        later = evaluate(w, plans)
        np.testing.assert_array_equal(later[0][:, :, :122], ids[:, :, :122])
        np.testing.assert_array_equal(later[1][:, :, 121], 1-answers[:, :, 121])

    def test_invalid_plans(self):
        w = make(1, 1, 32)
        for r in (dict(AGREEMENT, length=0), dict(AGREEMENT, keys=[2, 6]),
                  dict(AGREEMENT, table=16), dict(AGREEMENT, misses=12)):
            with self.assertRaises(ValueError):
                evaluate(w, [([r], 2)])
        with self.assertRaises(ValueError):
            evaluate(w, [([], -1)])


if __name__ == '__main__':
    unittest.main()
