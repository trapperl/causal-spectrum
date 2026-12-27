"""Integer conditional consequences versus an uncompressed row-by-row fit."""

import json
from math import isqrt
from random import Random
import unittest

from binary.consequence145 import Consequences


def brute(rows, history, action):
    raw = [(sum(abs(x-y) for x, y in zip(h, history, strict=True)), target)
           for h, a, target in rows if a == action]
    distances = sorted(d for d, _ in raw)
    nearest = distances[0]
    k = min(15, isqrt(len(raw)))
    cutoff = distances[k-1] if nearest else 0
    values = [target for d, target in raw if d <= cutoff]
    n = len(values)
    return (tuple((sum(v)+n//2)//n for v in zip(*values)),
            ((nearest+len(history)//2)//len(history), n))


class ConsequenceTests(unittest.TestCase):
    def test_empirical_sharing_preserves_anchor_distances_and_scales(self):
        # Two conditional distributions match under both actions. Each
        # action's counts have a different multiplier for the second key.
        rows = []
        for x, n, k in [(5, 1, 4), (25, 3, 2)]:
            rows.extend([((x,), 0, (0, 255))]*n + [((x,), 0, (2, 0))]*(2*n))
            rows.extend([((x,), 1, (255, 255))]*k)
        rows.extend([((35,), 0, (111, 0))]*2)
        fit = Consequences.fit(rows)
        self.assertEqual(fit.stats(), dict(rows=20, contexts=3, actions=2,
                                           classes=2, merged=1, confirmed=1))
        self.assertEqual(fit.support((5,), 0), (0, 3))
        self.assertEqual(fit.support((25,), 0), (0, 9))
        self.assertEqual(fit.support((30,), 0), (5, 11))
        self.assertEqual(fit.predict((30,), 0), brute(rows, (30,), 0)[0])
        self.assertEqual(fit.marginal(0), (17, 73))
        self.assertEqual(fit.marginal(1), (255, 255))
        reloaded = Consequences.from_dict(json.loads(json.dumps(fit.to_dict())))
        self.assertEqual(reloaded.to_dict(), fit.to_dict())
        for x in range(50):
            for a in range(2):
                self.assertEqual((reloaded.predict((x,), a), reloaded.support((x,), a)),
                                 brute(rows, (x,), a))

    def test_conflict_under_one_action_splits_and_preserves_old_fit(self):
        rows = [((i,), a, (42,)) for i in (10, 20) for a in (0, 1)]*3
        model = Consequences.fit(rows)
        self.assertEqual(model.stats()["merged"], 1)
        new = [((20,), 1, (2,))]
        updated = model.updated(new)
        self.assertEqual(updated.stats()["merged"], 0)
        self.assertEqual(updated.to_dict(), Consequences.fit(rows+new).to_dict())
        self.assertEqual(updated.predict((20,), 1), (32,))
        self.assertEqual(model.predict((20,), 1), (42,))
        self.assertEqual(updated.predict((10,), 1), (42,))
        self.assertEqual(updated.predict((20,), 0), (42,))

    def test_equal_means_missing_actions_and_singletons_cannot_merge(self):
        rows = [((1,), 0, (6,)), ((1,), 0, (8,))] + [((2,), 0, (7,))]*2
        rows += [((i,), 1, (3,)) for i in (1, 2)]*2
        rows += [((i,), 0, (7,)) for i in (3, 4)]*3
        rows += [((i,), a, (3,)) for i in (5, 6) for a in (0, 1)]
        self.assertEqual(Consequences.fit(rows).stats()["classes"], 6)

    def test_integer_prediction_matches_uncompressed_control_on_unseen_histories(self):
        rng = Random(145)
        rows = []
        for i in range(100):
            for a in (0, 1, 2):
                rows += [((i*2, 255-i), a, (a, i%3, 127+i%5))]*rng.randint(1, 9)
        m = Consequences.fit(reversed(rows))
        self.assertGreater(m.stats()["merged"], 0)
        before = m.to_dict()
        for i in (1, 11, 67, 121, 181, 255):
            for a in (0, 1, 2):
                query = (i, 255-i//2)
                estimate, support = brute(rows, query, a)
                self.assertEqual(m.predict(query, a), estimate)
                self.assertEqual(m.support(query, a), support)
        self.assertEqual(before, m.to_dict())

    def test_large_ties_and_signed_subtraction(self):
        # The nearest k are tied at a distance sum larger than an int16.
        rows = [((0,)*256, 100, (0,))]*150 + [((255,)*256, 100, (255,))]*150
        model = Consequences.fit(rows)
        key = (0, 255)*128
        self.assertEqual(model.support(key, 100), (128, 300))
        self.assertEqual(model.predict(key, 100), (128,))
        self.assertEqual(model.predict((0,)*256, 100), (0,))

    def test_unseen_action_and_invalid_byte_shapes_fail_closed(self):
        example = ((0,), 0, (1,))
        model = Consequences.fit([example])
        for bad in [[], [((True,), 0, (1,))], [((0,), -1, (1,))],
                    [((0,), 1, (256,))], [example, ((0, 1), 0, (1,))],
                    [example, ((0,), 0, (0, 1))]]:
            with self.assertRaises(ValueError):
                Consequences.fit(bad)
        with self.assertRaises(ValueError):
            model.predict((0,), 1)
        with self.assertRaises(ValueError):
            model.support((1, 2), 0)
        with self.assertRaises(ValueError):
            model.marginal(-1)


if __name__ == "__main__":
    unittest.main()
