"""Check that the active policy sees only requested prefixes and pays for each."""
import unittest

import numpy as np

from .active_policy import THRESHOLD, fixed, play, vector


def prefix(views, strength=0., proposed=3):
    return dict(views=views, proposed=proposed, strength=strength)


class Guarded(dict):
    """Only the observations an action sequence can reach are present."""

    def __getitem__(self, key):
        if key not in self:
            raise AssertionError(f'Read of an unrequested prefix at {key} views')
        return super().__getitem__(key)

    def get(self, key, default=None):
        return self[key]


class ActivePolicyTests(unittest.TestCase):
    def check_result(self, row, decision, a, b):
        self.assertEqual(row['decision'], decision)
        self.assertEqual((row['a'], row['b']), (a, b))
        self.assertEqual(row['cost'], a + b + int(b > 0))
        self.assertLessEqual(row['cost'], 8)

    def test_inclusive_threshold_locks_without_consulting_policy(self):
        def forbidden(*args):
            self.fail('The policy was called after a passing score')

        row = play(Guarded({1: prefix(1, THRESHOLD, 8)}), Guarded(), forbidden)
        self.check_result(row, 8, 1, 0)

    def test_pause_reads_neither_future_prefix_nor_other_sensor(self):
        a = Guarded({1: prefix(1, np.nextafter(THRESHOLD, 0.))})
        row = play(a, Guarded(), lambda *_: 'pause')
        self.check_result(row, None, 1, 0)
        self.assertTrue(row['early'])
        self.assertEqual(row['trace'], [['a', 1, 'pause']])

    def test_repeat_on_a_exhausts_budget_without_probing_b(self):
        seen = []

        def repeat(sensor, views, limit, record):
            seen.append((sensor, views, limit))
            return 'repeat'

        a = Guarded({t: prefix(t) for t in (1, 2, 4, 8)})
        self.check_result(play(a, Guarded(), repeat), None, 8, 0)
        self.assertEqual(seen, [('a', t, 8) for t in (1, 2, 4)])

    def test_switch_charges_setup_and_limits_affordable_b_prefixes(self):
        for switch_at, max_b in ((1, 4), (2, 4), (4, 2)):
            with self.subTest(switch_at=switch_at):
                seen = []

                def policy(sensor, views, limit, record):
                    self.assertEqual(views, record['views'])
                    seen.append((sensor, views, limit))
                    return 'switch' if sensor == 'a' and views == switch_at else 'repeat'

                a = Guarded({v: prefix(v) for v in (1, 2, 4) if v <= switch_at})
                b = Guarded({v: prefix(v) for v in (1, 2, 4) if v <= max_b})
                row = play(a, b, policy)
                self.check_result(row, None, switch_at, max_b)
                self.assertFalse(row['early'])
                self.assertEqual(seen, [('a', v, 8) for v in a] +
                                 [('b', v, max_b) for v in b if v < max_b])

    def test_identical_a_histories_force_same_actions_until_switch(self):
        def replay(b):
            trace = []

            def choose(sensor, views, limit, record):
                action = 'repeat' if views == 1 else 'switch'
                if sensor == 'b':
                    action = 'pause'
                trace.append((sensor, views, action))
                return action

            a = Guarded({1: prefix(1), 2: prefix(2)})
            return play(a, b, choose), trace

        hidden, first = replay(Guarded({1: prefix(1, THRESHOLD, 4)}))
        null, second = replay(Guarded({1: prefix(1)}))
        self.assertEqual(first, [('a', 1, 'repeat'), ('a', 2, 'switch')])
        self.assertEqual(second, first + [('b', 1, 'pause')])
        self.check_result(hidden, 4, 2, 1)
        self.check_result(null, None, 2, 1)
        self.assertEqual(hidden['trace'][:-1], null['trace'][:-1])
        self.assertEqual(hidden['trace'][-1], ['b', 1, 'commit'])
        self.assertEqual(null['trace'][-1], ['b', 1, 'pause'])

    def test_invalid_actions_and_second_switch_raise(self):
        for action in ('invalid', 'switch'):
            with self.subTest(action=action), self.assertRaises(ValueError):
                play(Guarded({1: prefix(1)}), Guarded({1: prefix(1)}),
                     lambda *_: action)

    def test_last_affordable_checkpoint_can_still_commit(self):
        a = Guarded({t: prefix(t) for t in (1, 2, 4)})
        b = Guarded({1: prefix(1), 2: prefix(2, THRESHOLD, 8)})

        def choose(sensor, views, limit, record):
            if views == limit:
                self.fail('The last affordable checkpoint needs no action')
            return 'switch' if sensor == 'a' and views == 4 else 'repeat'

        self.check_result(play(a, b, choose), 8, 4, 2)
        a[8] = prefix(8, THRESHOLD, 3)
        self.check_result(play(a, Guarded(), lambda *_: 'repeat'), 3, 8, 0)

    def test_every_fixed_schedule_pays_the_same_cost_as_active_play(self):
        for av in (1, 2, 4, 8):
            for bv in (0, 1, 2, 4):
                with self.subTest(av=av, bv=bv):
                    if av + bv + int(bv > 0) > 8:
                        with self.assertRaises(ValueError):
                            fixed(av, bv)
                        continue
                    a = Guarded({t: prefix(t) for t in (1, 2, 4, 8) if t <= av})
                    b = Guarded({t: prefix(t) for t in (1, 2, 4) if t <= bv})
                    self.check_result(play(a, b, fixed(av, bv)), None, av, bv)

    def test_feature_allowlist_and_dynamics_ablation(self):
        row = dict(prefix(2, .1), rank=2, ratio=3., explained=.22, tail=.18,
                   gap=.1, separation=.35, drift=.32, delta=.04, ari=.88)
        extra = dict(row, sigma_a=.5, sigma_b=.15, k=8, truth=8, seed=55,
                     split='test', family='hidden', future=1.)
        for dynamic in (True, False):
            x = np.asarray(vector(row, dynamic))
            self.assertEqual(x.ndim, 1)
            np.testing.assert_array_equal(x, vector(extra, dynamic))
            for key in ('drift', 'delta', 'ari'):
                changed = vector(dict(row, **{key: .01}), dynamic)
                self.assertEqual(np.array_equal(x, changed), not dynamic)


if __name__ == '__main__':
    unittest.main()
