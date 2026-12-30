"""Synthetic 174 growth, independent evidence, budget and persistence checks."""
import unittest
from types import SimpleNamespace

import numpy as np

if __package__:
    from .memory import Scope
    from .regrow import BASE, Discovery, Growth, charge, fold, install, regrow, traced_expand
    from .roles import Role
else:
    from memory import Scope
    from regrow import BASE, Discovery, Growth, charge, fold, install, regrow, traced_expand
    from roles import Role

BUDGET = 4 << 20


def cube(n, sources=24):
    raw = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
    return np.tile(raw, (sources, 1)), np.repeat(np.arange(sources), len(raw))


def restore(g, budget=BUDGET):
    state = g.state_dict()
    other = Growth(g.width, g.seed, budget)
    other.load_state_dict(state)
    if state != other.state_dict():
        raise AssertionError('state changed on reload')
    return other


class GrowthTest(unittest.TestCase):
    def test_disjoint_confirmations(self):
        x, s = cube(2)
        y = x[:, 0] ^ x[:, 1]
        g = Discovery(2, 173)
        f = fold(s, 0, g.seed)
        np.testing.assert_array_equal(f, fold(s, 17, g.seed))
        np.testing.assert_array_equal(f[::3], fold(s[::3], 2, g.seed))
        self.assertEqual([len(np.unique(s[f == i])) for i in range(3)], [12, 6, 6])
        self.assertEqual(sum(len(np.unique(s[f == i])) for i in range(3)), len(np.unique(s)))
        for bad in (1, 2):
            # The other two panels are perfect, one panel fails.
            flip = y ^ (f == bad)
            out, stats = regrow(g, x, flip, s, 0, BUDGET)
            self.assertFalse(out.live)
            self.assertGreater(stats['rejected'], 0)
        # Repeating a source 100 times does not satisfy the source threshold.
        out, stats = regrow(g, np.tile(x, (100, 1)), np.tile(y, 100),
                            np.tile(s % 4, 100), 0, BUDGET)
        self.assertEqual(stats['support'], 4)
        self.assertFalse(out.live)

    def test_compound_confirm_replay_revoke(self):
        x, s = cube(5)
        a, b = x[:, 0] ^ x[:, 1], x[:, 2] ^ x[:, 3]
        y = a | (b << 1)
        parent = Discovery(5, 173)
        first, st = regrow(parent, x, y, s, 0, BUDGET)
        self.assertFalse(parent.live)
        self.assertEqual(st['admitted'], 2)
        self.assertEqual(st['quotients'], 2)
        self.assertEqual(st['products'], 2)
        self.assertTrue(all(type(v) is int for v in st.values()))
        old = first.state_dict()
        for r in first.live:
            self.assertEqual(r.ids, [0, 1, 1, 0])
            self.assertEqual(sum(row[0] for row in r.rows), (fold(s, 0, first.seed) == 0).sum())
        # A new response requires two prior learned memberships together.
        y |= (a ^ b) << 2
        second, st = regrow(first, x, y, s, 1, BUDGET)
        self.assertEqual(st['compounds'], 1)
        self.assertEqual(second.live[-1].fields, sorted(r.key for r in first.live))
        self.assertEqual(second.state_dict()['live'][:2], old['live'])
        self.assertEqual(first.state_dict(), old)
        # A further response needs the discovered class and a new raw cue.
        y |= (a ^ b ^ x[:, 4]) << 3
        third, st = regrow(restore(second), x, y, s, 2, BUDGET)
        self.assertEqual(st['depth'], 3)
        last = third.live[-1]
        self.assertEqual(last.fields, [4, second.live[-1].key])
        z, ok = traced_expand(x, third.live)
        self.assertTrue(ok[last.key].all())
        np.testing.assert_array_equal(last.rate[last.apply(z)], y >> 3)
        # Replaying the same evidence does not increase counts or voters.
        again, st = regrow(restore(third), x, y, s, 3, BUDGET)
        self.assertEqual(st['admitted'], 0)
        self.assertEqual(again.state_dict()['live'], third.state_dict()['live'])
        with self.assertRaises(ValueError):
            regrow(again, x, y, s, 3, BUDGET)
        # Break one substitution and invalidate every dependent identity.
        y[0] ^= 1
        changed, st = regrow(again, x, y, s, 4, BUDGET)
        self.assertEqual(st['revoked'], 3)
        old_ids = {(r.key, r.generation) for r in again.live if r.bit != 1}
        self.assertTrue(old_ids.isdisjoint((r.key, r.generation) for r in changed.live))
        self.assertIn(first.live[1], changed.live)
        self.assertEqual(changed.state_dict(), regrow(restore(again), x, y, s, 4, BUDGET)[0].state_dict())

    def test_frozen_legacy_and_budget(self):
        x, s = cube(2)
        y = x[:, 0] ^ x[:, 1]
        g = Discovery(2, 173)
        grown, stats = regrow(g, x, y, s, 0, BUDGET)
        exact = charge(grown)
        self.assertEqual(stats['bytes'], exact)
        for budget in (BASE, exact-1):
            stopped, refused = regrow(g, x, y, s, 0, budget)
            self.assertEqual(refused['refused'], 1)
            self.assertFalse(stopped.live)
            self.assertLessEqual(refused['bytes'], budget)
        self.assertEqual(len(regrow(g, x, y, s, 0, exact)[0].live), 1)
        # Inherited keys may have holes. Never compact or reinterpret them.
        role = grown.state_dict()['live'][0]
        role.update(key=33, generation=96)
        g.live = [Role(**role)]
        g.stats['published'] = 1
        state = g.state_dict()
        replica, st = regrow(g, x, y, s, 0, exact)
        self.assertEqual(restore(replica, exact).state_dict()['live'], state['live'])
        with self.assertRaises(ValueError):
            regrow(g, x, y, s, 1, exact-1)
        self.assertEqual(g.state_dict(), state)
        with self.assertRaises(ValueError):
            restore(replica, exact-1)

    def test_above_32_and_real_scope_reload(self):
        rng = np.random.default_rng(73)
        src = np.repeat(np.arange(96), 12)
        y = rng.integers(2, size=len(src), dtype=np.uint8)
        x = y[:, None] ^ (rng.random((len(src), 73)) < .2)
        s = Scope(0)
        for epoch in range(4):
            s.graph, stats = regrow(s.graph, x, y, src, epoch, BUDGET)
            self.assertLessEqual(stats['bytes'], BUDGET)
        self.assertGreater(len(s.graph.live), 32)
        other = Scope(0)
        install(SimpleNamespace(scopes=[other]), BUDGET)
        other.load_state_dict(s.state_dict())
        self.assertEqual(other.state_dict(), s.state_dict())
        with self.assertRaises(ValueError):
            install(SimpleNamespace(scopes=[other]), BUDGET)
        bad = s.graph.state_dict()
        bad['live'][0]['fields'][0] = bad['live'][0]['key']
        with self.assertRaises(ValueError):
            other.graph.load_state_dict(bad)

    def test_source_margin_noise_and_signal(self):
        # Full census size for a real scope, entirely synthetic observations.
        rng = np.random.default_rng(173)
        x = rng.integers(2, size=(28800, 73), dtype=np.uint8)
        s = np.repeat(np.arange(1200), 24)
        y = rng.integers(256, size=len(s), dtype=np.uint8)
        graph, st = regrow(Discovery(73, 17300), x, y, s, 0, BUDGET)
        self.assertEqual(st['support'], 1200)
        self.assertGreater(st['margin_rejected'], 0)
        self.assertFalse(graph.live)
        y = x[:, 0] ^ x[:, 1] ^ (rng.random(len(x)) < .22)
        graph, st = regrow(Discovery(3, 719), x[:, :3], y, s, 0, BUDGET)
        self.assertTrue(any(r.fields == [0, 1] and r.bit == 0 for r in graph.live))
        # A single observation may not be counted as many recordings.
        with self.assertRaises(ValueError):
            regrow(graph, x[:, :3], y, s-1, 1, BUDGET)


if __name__ == '__main__':
    unittest.main()
