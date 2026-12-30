"""Finite, fully enumerated checks of role discovery and withdrawal."""
import unittest

import numpy as np

if __package__:
    from .roles import Discovery, Role, classes, counts, expand, residuals, run, spell, witness, traced_expand
else:
    from roles import Discovery, Role, classes, counts, expand, residuals, run, spell, witness, traced_expand


def cube(n):
    return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)


def recording_block(start):
    # All three-bit spellings occur once in each recording. The second
    # response needs the first joint law and an extra cue.
    x = np.tile(cube(3), (8, 1))
    parity = x[:, 0] ^ x[:, 1]
    y = parity | ((parity ^ x[:, 2]) << 1)
    src = np.repeat(np.arange(start, start + 8, dtype=np.int32), 8)
    return x, y, src, start + 8


def restore(d):
    saved = d.state_dict()
    other = Discovery(d.width, d.seed)
    other.load_state_dict(saved)
    if other.state_dict() != saved:
        raise AssertionError("role state changed on reload")
    return other


class RolesTest(unittest.TestCase):
    def test_pullback(self):
        # Every prefix must induce precisely one state per distinct tuple
        # of consequences over ALL possible suffixes, at every boundary.
        for n in (1, 2, 4, 8):
            x = cube(n)
            y = ((x.sum(1) % 3) ^ x[:, 0].astype(np.uint64)).astype(np.int64)
            levels = residuals(y.tolist())
            np.testing.assert_array_equal(run(levels, x), y)
            for k in range(n + 1):
                prefix = cube(k)
                labels = run(levels[:k], prefix)
                effects = y.reshape(-1, 1 << k).T
                swap = (effects[:, None, :] == effects[None, :, :]).all(axis=2)
                np.testing.assert_array_equal(labels[:, None] == labels[None, :], swap)
        for bad in ([], [0], [1, 1, 0], list(range(512))):
            with self.assertRaises(ValueError):
                residuals(bad)

    def test_witness(self):
        x = cube(4)
        y = x[:, 0] ^ x[:, 1] ^ x[:, 3]
        fields = witness(x, y, 0, [3, 2, 1, 0])
        self.assertEqual(fields, (0, 1, 3))
        opposite = x[y != y[0]]
        self.assertFalse((opposite[:, fields] == x[0, fields]).all(1).any())
        for f in fields:
            rest = [j for j in fields if f != j]
            self.assertTrue((opposite[:, rest] == x[0, rest]).all(1).any())
        self.assertEqual(witness(x, y, 0, [0, 1, 2]), ())
        self.assertEqual(witness(x, y * 0, 0, [0, 1, 2, 3]), ())

    def test_unknown(self):
        # Rows 0 and 1 have equal empirical odds. Even many samples of row
        # 2 in a single recording provide insufficient independent support.
        rows = [[8, 2, 4], [16, 4, 8], [40, 10, 1], [0, 0, 0]]
        self.assertEqual(classes(rows), [0, 0, 1, 2])
        self.assertEqual(classes([[0, 0, 0]] * 4), list(range(4)))
        r = Role(2, [0, 1], 0, rows, 1, -1, 32)
        ids = r.apply(cube(2))
        np.testing.assert_array_equal(r.known[ids], [True, True, False, False])
        np.testing.assert_array_equal(r.reps[ids], [0, 0, 2, 3])
        np.testing.assert_array_equal(expand(cube(2), [r])[:, 2], [1, 1, 0, 0])
        np.testing.assert_array_equal(r.gain(cube(2), np.zeros(4, np.uint8))[2:], [0, 0])
        with self.assertRaises(ValueError):
            Role(2, [0, 1], 0, [[0, 0, 0]] * 4, 1, -1, 32)

    def test_publish_restore_and_revoke(self):
        d = Discovery(3, 1)
        x, y, src, _ = recording_block(0)
        # Every individual input is completely uninformative about bit 0.
        for f in range(3):
            table = counts(x, y, src, (f,), 0)
            np.testing.assert_array_equal(table[:, 0], table[:, 1] * 2)
        for start in range(0, 32, 8):
            d.update(*recording_block(start))
        self.assertFalse(d.live)
        self.assertTrue(any(r.fields == [0, 1] and r.bit == 0 for r in d.pending))
        copy = restore(d)
        for graph in (d, copy):
            for start in range(32, 64, 8):
                graph.update(*recording_block(start))
            parent = next(r for r in graph.live if r.fields == [0, 1] and r.bit == 0)
            self.assertTrue(parent.merged)
            self.assertEqual(parent.ids, [0, 1, 1, 0])
            self.assertFalse(any(r.depth > 1 for r in graph.live))
            self.assertTrue(any(parent.key in r.fields and 2 in r.fields for r in graph.pending))
        self.assertEqual(copy.state_dict(), d.state_dict())
        for graph in (d, copy):
            for start in range(64, 96, 8):
                graph.update(*recording_block(start))
        self.assertEqual(copy.state_dict(), d.state_dict())
        child = next(r for r in d.live if r.fields == [2, parent.key] and r.bit == 1)
        self.assertEqual(child.depth, 2)
        self.assertGreater(d.stats['child_swaps'], 0)
        self.assertGreater(d.stats['products'], 0)
        z = expand(x, d.live)
        np.testing.assert_array_equal(child.rate[child.apply(z)], (y >> 1) & 1)
        self.assertTrue(np.all(child.gain(z, y) > 0))
        self.assertGreater(len(np.unique(spell(z, child.fields))), 2)
        copy = restore(d)
        x, y, src, end = recording_block(96)
        y[0] ^= 1  # distinguish two previously interchangeable spellings
        for graph in (d, copy):
            graph.update(x, y, src, end)
            self.assertFalse(any(r.key in (parent.key, child.key) for r in graph.live))
            self.assertFalse(any(parent.key in r.fields for r in graph.pending))
            self.assertGreaterEqual(graph.stats['invalidated'], 2)
        self.assertEqual(copy.state_dict(), d.state_dict())

    def test_unknown_ancestor(self):
        # A missing membership bit looks like 0 to the next table. Even if
        # its row is known there, it must not certify a swap or break one.
        parent = Role(2, [0, 1], 0, [[4, 0, 4], [4, 4, 4], [4, 4, 4], [0, 0, 0]], 1, -1, 32)
        child = Role(3, [0, 2], 1, [[4, 0, 4], [4, 0, 4], [4, 4, 4], [4, 4, 4]], 2, -1, 64)
        d = Discovery(2, 1)
        d.live = [parent, child]
        for graph in (d, restore(d)):
            z, verified = traced_expand(cube(2), graph.live)
            self.assertTrue(child.known[child.apply(z)].all())
            np.testing.assert_array_equal(verified[3], [True, True, True, False])
            graph.update(cube(2)[3:], np.array([2]), np.array([96]), 104)
            self.assertEqual(len(graph.live), 2)

    def test_no_tautological_chain(self):
        d = Discovery(2, 173)
        for start in range(0, 160, 8):
            x, y, src, end = recording_block(start)
            d.update(x[:, :2], y & 1, src, end)
        self.assertEqual(d.stats['published'], 1)
        self.assertEqual(d.stats['max_depth'], 1)
        self.assertEqual(d.stats['compounds'], 0)
        self.assertEqual(restore(d).state_dict(), d.state_dict())


if __name__ == '__main__':
    unittest.main()
