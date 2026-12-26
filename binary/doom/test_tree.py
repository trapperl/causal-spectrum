import json
import unittest

import numpy as np

from binary.doom.tree import Tree, _purity, _signature


def row(*features):
    return tuple(features) + (0,) * (64 - len(features))


class TreeTests(unittest.TestCase):
    def test_counts_for_nonconsecutive_actions(self):
        t = Tree.fit([row()] * 5, [0, 0, 17, 17, 17], [2, 2, 0, 1, 7])
        self.assertEqual(t.predict(row()), {
            0: (0, 0, 2, 0, 0, 0, 0, 0),
            17: (1, 1, 0, 0, 0, 0, 0, 1)})
        self.assertNotIn(1, t.predict(row()))

    def test_action_and_outcome_both_drive_splits(self):
        x = [row(0), row(1)] * 20
        for a, y in [([0, 3], [7, 7]), ([0, 0], [2, 6])]:
            t = Tree.fit(x, a * 20, y * 20, merge=True)
            for i in range(2):
                p = t.predict(row(i))
                self.assertEqual(list(p), [a[i]])
                self.assertEqual(p[a[i]][y[i]], 20)
            p, node, fallback = t.predict_with_trace(row(2))
            self.assertEqual(node, 0)
            self.assertTrue(fallback)
            self.assertEqual(sum(map(sum, p.values())), 40)

    def test_opposite_action_effects_do_not_merge(self):
        # Overall outcome rates are equal in both views.
        x = [row(0), row(0), row(1), row(1)] * 40
        t = Tree.fit(x, [0, 1, 0, 1] * 40, [0, 4, 4, 0] * 40, merge=True)
        self.assertEqual(t.merges, 0)
        self.assertEqual(t.predict(row(0))[0][4], 0)
        self.assertEqual(t.predict(row(1))[0][4], 40)

    def test_unknown_answer_retains_nearest_parent(self):
        x = [row(y % 2, (y // 2) % 2, y // 4) for y in range(8)] * 32
        t = Tree.fit(x, [0] * len(x), list(range(8)) * 32)
        p, node, fallback = t.predict_with_trace(row(0, 0, 2))
        self.assertNotEqual(node, 0)
        self.assertTrue(fallback)
        self.assertEqual(p[0], (32, 0, 0, 0, 32, 0, 0, 0))

    def test_pair_split_reuses_matching_leaves_and_roundtrips(self):
        x = [row(i, j) for i in range(2) for j in range(2)] * 20
        a = [3] * len(x)
        y = [0, 7, 7, 0] * 20
        baseline = Tree.fit(x, a, y)
        merged = Tree.fit(x, a, y, merge=True)
        self.assertEqual(len(baseline.nodes), 5)
        self.assertEqual(len(merged.nodes), 3)
        self.assertEqual(merged.merges, 2)
        self.assertEqual(merged.predict(row(1, 0))[3][7], 40)
        self.assertEqual(baseline.predict(row(1, 0))[3][7], 20)
        d = json.loads(json.dumps(merged.to_dict()))
        other = Tree.from_dict(d)
        self.assertEqual(other.to_dict(), d)
        for obs in x + [row(2, 1)]:
            self.assertEqual(other.predict_with_trace(obs), merged.predict_with_trace(obs))
        again = Tree.fit(x[::-1], a[::-1], y[::-1], merge=True)
        self.assertEqual(again.to_dict(), d)

    def test_agreeing_marginals_but_conflicting_next_feature(self):
        x = np.asarray([row(0), row(1)], dtype=np.uint8)
        y = np.array([0, 1], dtype=np.int32)
        counts = np.array([1, 1], dtype=np.int64)
        key = _signature(x, y, 2, counts)
        self.assertNotEqual(key, _signature(x, y[::-1], 2, counts))
        self.assertEqual(key, _signature(x.repeat(2, 0), y.repeat(2), 2, 2 * counts))

    def test_exact_arithmetic_at_limit(self):
        n = 1 << 23
        for a in [0, 17, n // 2, n - 1, n]:
            h = np.array([[a, n - a], [0, 0]], dtype=np.int64)
            want = (a ** 2 + (n - a) ** 2) * 4096 // n
            self.assertEqual(int(_purity(h)), want)

    def test_invalid_inputs(self):
        for x, a, o in [([], [], []), ([row(3)], [0], [0]), ([row()], [], [0]),
                        ([row()], [-1], [0]), ([row()], [0], [8]),
                        ([(1, 2)], [0], [1]), ([row()], [0], [1.5])]:
            with self.assertRaises(ValueError):
                Tree.fit(x, a, o)


if __name__ == "__main__":
    unittest.main()
