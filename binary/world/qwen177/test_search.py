"""177 search contracts on tiny CPU arrays and scripted forecast conflicts."""

import itertools
import json
import unittest

import numpy as np

from binary.world.qwen177.search import Ranking, prune, recipe, restore
from binary.world.qwen177.structure import DOWN, O, Edit, Plan


CONFIG = dict(hidden_size=4, head_dim=2, num_attention_heads=4,
              num_key_value_heads=2, num_hidden_layers=2,
              intermediate_size=3, vocab_size=17)


def _rank(confirmation):
    rank = Ranking(Plan(CONFIG), rows=1)
    # Coordinates 0 and 1 have identical signs. The other two vary freely.
    signs = np.array(list(itertools.product((-1., 1.), repeat=3)))[:, [0, 0, 1, 2]]

    def batch(a):
        observations = np.broadcast_to(a, (8, a.shape[-1]))
        return np.stack([observations, np.full_like(observations, confirmation)])

    for i in range(2):
        x, y = batch(np.zeros(4)), batch(signs * (4 if i == 0 else 1))
        # All output columns have equal norm except the first neuron in
        # layer zero, whose output reads it with a factor of three.
        w = {O: np.ones((4, 8)), DOWN: np.ones((4, 3))}
        if i == 0:
            w[DOWN][:, 0] = 3
        heads = batch(np.repeat(([3., 1., 4., 2.], [2., 2., 0., 1.])[i], 2))
        neurons = batch(np.array(([1., 1., 2.], [1., 4., 0.])[i]))
        rank(i, w, x, y, heads, neurons)
    pairs, edits = rank.finish()
    return pairs, list(edits)


class SearchTest(unittest.TestCase):
    def test_order_and_confirmation_isolation(self):
        expected = [
            Edit("neuron", 1, 2), Edit("head", 1, 2), Edit("kv", 1, 1),
            Edit("residual", drop=1, keep=0), Edit("layer", 1),
            Edit("neuron", 0, 1), Edit("head", 0, 1), Edit("kv", 1, 0), Edit("layer", 0),
            Edit("neuron", 1, 0), Edit("head", 1, 3), Edit("kv", 0, 0),
            Edit("neuron", 0, 2), Edit("head", 0, 3), Edit("kv", 0, 1),
            Edit("neuron", 0, 0), Edit("head", 1, 0),
            Edit("neuron", 1, 1), Edit("head", 1, 1),
            Edit("head", 0, 0), Edit("head", 0, 2),
        ]
        for withheld in (0., 99., np.nan):
            self.assertEqual(_rank(withheld), (1, expected))
        with self.assertRaises(ValueError):
            Ranking(Plan(CONFIG), rows=1).finish()

    def test_witness_replay_and_earliest_broken_ancestor(self):
        edits = (Edit("neuron", 0, 0), Edit("head", 1, 0),
                 Edit("kv", 1, 0), Edit("residual", drop=1, keep=0))
        calls, records = [], []

        def stream():
            yield from edits
            self.fail("requested another candidate after the first change")

        def oracle(plan):
            calls.append(plan.edits)
            # Distinct later failures on replay, including one new witness
            # and one already stored. Every ancestor must still be tested.
            result = np.zeros(10, dtype=bool)
            result[{4: [5, 9], 6: [3, 9], 7: [6]}.get(len(calls), [])] = True
            return result

        def save(plan, memory, failed, report):
            records.append((plan.edits, memory, failed, report["status"]))

        plan, report = prune(Plan(CONFIG), stream(), oracle, save)
        self.assertEqual(calls, [edits[:n] for n in (1, 2, 3, 4, 1, 2, 3)])
        self.assertEqual(records[4], (edits[:3], [5, 9], edits[-1], "replaying"))
        self.assertEqual(records[-1], (edits[:1], [3, 5, 6, 9], edits[-1], "first_change"))
        self.assertEqual(plan.edits, edits[:1])
        self.assertEqual(report, dict(status="first_change", admitted=1,
                                     by_kind={"neuron": 1}, tensor_bytes=plan.nbytes,
                                     replayed=3, revoked=2, witnesses=4,
                                     failed_kind="residual"))

    def test_first_candidate_breaks(self):
        original = Plan(CONFIG)
        plan, report = prune(original, [Edit("head", 0, 3)], lambda _: np.array([0, 1]),
                             lambda *args: None)
        self.assertEqual(plan.edits, ())
        self.assertEqual(report["tensor_bytes"], original.nbytes)
        self.assertEqual((report["witnesses"], report["replayed"], report["revoked"]),
                         (1, 0, 0))

    def test_replay_preserves_stable_versions(self):
        edits = (Edit("neuron", 1, 2), Edit("kv", 0, 1), Edit("layer", 0))

        def oracle(plan):
            return np.array([False, False, plan.edits == edits])

        plan, report = prune(Plan(CONFIG), edits, oracle, lambda *args: None)
        self.assertEqual(plan.edits, edits[:2])
        self.assertEqual((report["replayed"], report["revoked"]), (2, 0))

    def test_dead_and_last_units_are_skipped(self):
        accepted = (Edit("head", 0, 1), Edit("kv", 0, 0), Edit("head", 0, 3),
                    Edit("neuron", 0, 0), Edit("neuron", 0, 1), Edit("layer", 0))
        stream = [*accepted[:2], Edit("head", 0, 0), Edit("kv", 0, 0),
                  Edit("kv", 0, 1), accepted[2], Edit("head", 0, 2),
                  *accepted[3:5], Edit("neuron", 0, 2), accepted[-1],
                  Edit("layer", 0), Edit("neuron", 0, 2), Edit("head", 0, 2)]
        sizes = []

        def oracle(plan):
            sizes.append(plan.nbytes)
            return np.zeros(3, dtype=bool)

        plan, report = prune(Plan(CONFIG), stream, oracle, lambda *args: None)
        self.assertEqual(plan.edits, accepted)
        self.assertEqual(len(sizes), len(accepted))
        self.assertTrue(all(b < a for a, b in zip(sizes, sizes[1:])))
        self.assertEqual(report["status"], "exhausted")

    def test_recipe_round_trip(self):
        plan = Plan(CONFIG, [Edit("neuron", 0, 1), Edit("head", 0, 1),
                             Edit("kv", 0, 1), Edit("residual", drop=2, keep=3),
                             Edit("layer", 1)])
        saved = json.loads(json.dumps(recipe(plan)))
        rebuilt = restore(CONFIG, saved)
        self.assertEqual(rebuilt.edits, plan.edits)
        self.assertEqual(rebuilt.nbytes, plan.nbytes)
        self.assertEqual(rebuilt.routing, {0: [0]})
        self.assertEqual(rebuilt.folds, {2: 3})
        np.testing.assert_array_equal(rebuilt.mass, [1, 1, 2])
        with self.assertRaises(ValueError):
            restore(CONFIG, saved + [saved[3]])


if __name__ == "__main__":
    unittest.main()
