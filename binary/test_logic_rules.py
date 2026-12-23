"""Direct checks on the table learner without any simulator functions."""
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np

import logic_rules as rules


def rows(width):
    return np.array(list(product((0, 1), repeat=width)), dtype=np.uint8)


class LogicRuleTests(unittest.TestCase):
    def test_every_three_bit_function(self):
        x = rows(3)
        # Every possible labeling of the eight rows, including both constants.
        tables = rows(8).T
        order = np.random.default_rng(592).permutation(len(x))
        model = rules.fit(x[order], tables[order])
        np.testing.assert_array_equal(rules.predict(model, x), tables)
        for table, choices in zip(tables.T, model['rules']):
            # An essential input changes some output when independently flipped.
            essential = [j for j in range(3)
                         if np.any(table != table[np.arange(8) ^ (4 >> j)])]
            self.assertEqual([keys for keys, _ in choices], [essential])

    def test_compound_expression_in_unseen_contexts(self):
        x = rows(7)
        train = np.bitwise_xor.reduce(x, axis=1) == 0
        a, b, c = x[:, 5], x[:, 0], x[:, 3]
        y = ((a & b) | ((a ^ 1) & c))[:, None]
        model = rules.fit(x[train], y[train])
        self.assertEqual([k for k, _ in model['rules'][0]], [[0, 3, 5]])
        np.testing.assert_array_equal(rules.predict(model, x[~train]), y[~train])
        too_small = rules.fit(x[train], y[train], width=2)
        self.assertTrue((rules.predict(too_small, x[~train]) == -1).all())

    def test_missing_row_can_be_either_value(self):
        x = rows(2)
        p, q = x.T
        y = np.column_stack((p | q, p ^ q))
        np.testing.assert_array_equal(y[:-1, 0], y[:-1, 1])
        self.assertNotEqual(*y[-1])
        model = rules.fit(x[:-1], y[:-1], width=2)
        np.testing.assert_array_equal(rules.predict(model, x[:-1]), y[:-1])
        np.testing.assert_array_equal(rules.predict(model, x[-1:]), [[-1, -1]])

    def test_tied_minimal_supports_keep_only_agreements(self):
        x = np.array([[0, 0, 1], [1, 1, 0]], dtype=np.uint8)
        model = rules.fit(x, x[:, :1])
        self.assertEqual([k for k, _ in model['rules'][0]], [[0], [1], [2]])
        np.testing.assert_array_equal(rules.predict(model, x), x[:, :1])
        # Even if the first and third rules agree, a dissenting rule matters.
        np.testing.assert_array_equal(rules.predict(model, [[0, 1, 1], [1, 1, 1]]),
                                      [[-1], [-1]])

    def test_contradictions_and_robust_majority(self):
        x = rows(2)
        y = (x[:, 0] ^ x[:, 1])[:, None]
        train = np.repeat(x, 7, axis=0)
        labels = np.repeat(y, 7, axis=0)
        labels[::7] ^= 1
        exact = rules.fit(train, labels, width=2)
        robust = rules.fit(train, labels, width=2, mode='robust')
        self.assertTrue((rules.predict(exact, x) == -1).all())
        np.testing.assert_array_equal(rules.predict(robust, x), y)
        tied = rules.fit([[0], [0]], [[0], [1]], width=0, mode='robust')
        np.testing.assert_array_equal(rules.predict(tied, [[0]]), [[-1]])

    def test_save_load_and_forecast_with_unresolved_state(self):
        x = rows(3)
        bank = [rules.fit(x, x[:, [1, 0]]), rules.fit(x, x[:, :2] ^ 1)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'bank.json'
            rules.save(path, bank)
            loaded = rules.load(path)
            self.assertEqual(loaded, bank)
        state = np.array([[1, 0], [1, 1], [1, -1]], dtype=np.int8)
        action = np.array([0, 1, 1])
        distractors = np.array([[1], [0], [1]], dtype=np.uint8)
        predicted = rules.advance(loaded, state, action, distractors)
        np.testing.assert_array_equal(predicted, [[0, 1], [0, 0], [-1, -1]])
        again = rules.advance(loaded, predicted, 1-action, 1-distractors)
        np.testing.assert_array_equal(again, [[1, 0], [0, 0], [-1, -1]])

    def test_invalid_inputs(self):
        x = rows(3)
        for bad in (x[0], x[:0], x+2, x.astype(float)):
            with self.assertRaises(ValueError):
                rules.fit(bad, x)
        for kwargs in ({'width': -1}, {'width': 4}, {'mode': 'bad'}):
            with self.assertRaises(ValueError):
                rules.fit(x, x, **kwargs)
        with self.assertRaises(ValueError):
            rules.fit(x, x[:-1])
        model = rules.fit(x, x[:, :2])
        with self.assertRaises(ValueError):
            rules.predict(model, x[:, :2])
        for invalid in (np.full(len(x), -1), np.ones(len(x), int), np.zeros(len(x), float)):
            with self.assertRaises(ValueError):
                rules.advance([model], x[:, :2], invalid, x[:, 2:])
        with self.assertRaises(ValueError):
            rules.advance([model], x[:, :2], np.zeros(len(x)-1, int), x[:, 2:])


if __name__ == '__main__':
    unittest.main()
