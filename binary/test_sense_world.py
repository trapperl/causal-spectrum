"""Check sensor decoding and matched counterfactuals without fitting any rule."""
import unittest

import numpy as np

import sense_world as world


class SenseWorldTests(unittest.TestCase):
    def test_integer_adapters(self):
        for sense in ('vision', 'audio', 'touch'):
            plan = np.tile(np.arange(3, dtype=np.uint8), (3, 8, 8, 1))
            raw = world._render(sense, plan, np.random.default_rng(31))
            self.assertEqual(raw.dtype.kind, 'i')
            np.testing.assert_array_equal(world.read(sense, raw), plan)
            np.testing.assert_array_equal(world.read(sense, raw * 0), np.zeros_like(plan))
        with self.assertRaises(ValueError):
            world.read('unknown', np.zeros((1, 2)))

    def test_targets_and_balance(self):
        f = np.array([[v, a, t] for v in range(2) for a in range(2) for t in range(2)])
        y = world.targets(f)
        self.assertEqual(y.dtype, np.uint8)
        np.testing.assert_array_equal(y[:, 0], [0,0,1,1,0,1,0,1])
        np.testing.assert_array_equal(y[:, 1], [0,1,1,0,1,0,0,1])
        with self.assertRaises(ValueError):
            world.targets([[1, 2, 0]])

    def test_split_design(self):
        for seed in world.SEEDS:
            wire = world.channels(seed)
            self.assertEqual(sorted(sum(wire.values(), [])), list(range(9)))
            v, a, t = [wire[name][0] for name in ('vision', 'audio', 'touch')]
            known = set()
            for split, (groups, frames, low, high) in world.SPLITS.items():
                x, f, ids = world.make(seed, split)
                self.assertEqual(x.shape, (groups*8, frames, 9))
                self.assertEqual(x.dtype, np.uint8)
                self.assertEqual(f.shape, (groups*8, 3))
                self.assertTrue((x <= 2).all())
                self.assertTrue(((f == 0) | (f == 1)).all())
                np.testing.assert_array_equal(np.bincount(ids), np.full(groups, 8))
                # No complete episode, including any distractors, is reused.
                rows = {row.tobytes() for row in x}
                self.assertEqual(len(rows), len(x))
                self.assertTrue(known.isdisjoint(rows))
                known.update(rows)
                for sense in ('audio', 'touch'):
                    for j in wire[sense]:
                        counts = (x[:, :, j] != 0).sum(1)
                        self.assertEqual((counts.min(), counts.max()), (low, high))
                        self.assertFalse(x[:, -2:, j].any())
                        self.assertGreater(len(set(map(bytes, x[:, :, j]))), groups // 2)
                self.assertFalse(x[:, :-1, wire['vision']].any())
                self.assertTrue(x[:, -1, wire['vision']].all())
                # Independently reconstruct latent facts only from sensor history.
                observed = x[:, :, a]
                latest = frames - 1 - (observed[:, ::-1] > 0).argmax(1)
                np.testing.assert_array_equal(x[:, -1, v]-1, f[:, 0])
                np.testing.assert_array_equal(observed[np.arange(len(x)), latest]-1, f[:, 1])
                np.testing.assert_array_equal((x[:, :, t] == 2).sum(1) % 2, f[:, 2])
                # Pair variants by their factors, never by the shuffled row order.
                keys = f @ [4, 2, 1]
                order = np.argsort(8*ids + keys)
                np.testing.assert_array_equal((8*ids + keys)[order], np.arange(len(x)))
                grid = x[order].reshape(groups, 8, frames, 9)
                for mask, j in ((4, v), (2, a), (1, t)):
                    delta = grid != grid[:, np.arange(8) ^ mask]
                    self.assertTrue((delta.sum((2,3)) == 1).all())
                    self.assertTrue((delta[..., j].sum(2) == 1).all())
                    if j == t:
                        slot = delta[:, 0, :, j].argmax(1)
                        self.assertGreater(len(np.unique(slot)), 3)
                # Each matched group shares every event's presence and exact timing.
                self.assertTrue(((grid != 0) == (grid[:, :1] != 0)).all())

    def test_raw_and_decoded_alignment(self):
        for seed in world.SEEDS:
            layout = np.asarray(world.raw_layout(seed))
            self.assertEqual(layout.shape, (78,))
            order = np.random.default_rng([87803, seed]).permutation(78)
            inverse = np.argsort(order)
            for split in world.SPLITS:
                x, f, ids = world.make(seed, split)
                raw, facts, groups = world.make_raw(seed, split)
                self.assertEqual(raw.shape, (*x.shape[:2], 78))
                self.assertEqual(raw.dtype, np.int8)
                self.assertTrue((np.abs(raw) <= 11).all())
                np.testing.assert_array_equal(facts, f)
                np.testing.assert_array_equal(groups, ids)
                offset = 0
                for sense, sample_shape in [('vision', (2,4)), ('audio', (16,)), ('touch', (2,))]:
                    for j in world.channels(seed)[sense]:
                        width = int(np.prod(sample_shape))
                        columns = inverse[offset:offset+width]
                        self.assertTrue((layout[columns] == j).all())
                        panel = raw[..., columns].reshape(*x.shape[:2], *sample_shape)
                        np.testing.assert_array_equal(world.read(sense, panel), x[..., j])
                        offset += width
                self.assertEqual(offset, 78)

    def test_reproducibility(self):
        for split in world.SPLITS:
            for first, again in zip(world.make(11, split), world.make(11, split)):
                np.testing.assert_array_equal(first, again)


if __name__ == '__main__':
    unittest.main()
