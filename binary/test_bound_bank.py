"""Verify context enumeration and replay all saved recipes independently."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

import bound_bank as bank
from sheet_world import ROWS, execute, read


class BoundBankTests(unittest.TestCase):
    def test_coverage_order_and_witnesses(self):
        table, n = bank.library()
        self.assertEqual((table.shape, n, table.dtype), ((25711, 64), 1992, np.uint8))
        self.assertIs(table, bank.library()[0])
        self.assertFalse(table.flags.writeable)
        with self.assertRaises(ValueError):
            table.setflags(write=True)
        rows = list(map(bytes, table))
        self.assertEqual(len(set(rows)), len(rows))
        self.assertEqual(rows[:n], sorted(rows[:n]))
        self.assertEqual(rows[n:], sorted(rows[n:]))

        # Enumerate all original programs through the 005 simulator.
        leaves = list(product(range(6), range(3), range(3)))
        p = np.array([(a,b,(k,3,4)) for a,b,k in product(leaves, leaves, range(6))])
        self.assertEqual(len(p), 17496)
        mapping = np.broadcast_to(np.arange(6), (len(p), 6))
        old = execute(mapping, p)
        self.assertEqual(set(map(bytes, old)), set(rows[:n]))

        # Check reachability of every returned recipe with the simulator,
        # including both operand orders of the new final instruction.
        recipes = [bank.witness(i) for i in range(len(table))]
        self.assertEqual(list(map(len, recipes)), [3]*n+[4]*(len(table)-n))
        p = np.array([r[:3] for r in recipes])
        wiring = np.broadcast_to(np.arange(6), (len(table), 6))
        f = execute(wiring, p)
        np.testing.assert_array_equal(f[:n], table[:n])
        button, a, b = np.array([r[3] for r in recipes[n:]]).T
        self.assertTrue((((a == 5) & (b < 3)) | ((b == 5) & (a < 3))).all())
        raw = ROWS.T[np.minimum(a,b)]
        x = np.where(a[:, None] == 5, f[n:], raw)
        y = np.where(b[:, None] == 5, f[n:], raw)
        np.testing.assert_array_equal(read(wiring[n:], button, x, y), table[n:])

    def test_all_extensions_included(self):
        table, n = bank.library()
        known = set(map(bytes, table))
        # Re-evaluate all possible endings via simulator calls on 1,992 rows.
        mapping = np.broadcast_to(np.arange(6), (n, 6))
        for op, raw in product(range(6), ROWS.T):
            operand = np.broadcast_to(raw, (n,64))
            for x, y in ((table[:n], operand), (operand, table[:n])):
                output = read(mapping, np.full(n, op), x, y)
                self.assertTrue(known.issuperset(map(bytes, output)))

    def test_calibration_covers_all_contexts_and_survives_permutation(self):
        with patch('bound_bank.read', wraps=read) as call:
            alternate, cutoff = bank.build([[5, 2, 0, 4, 1, 3]])
        self.assertEqual(call.call_count, 1)
        _, buttons, left, right = call.call_args.args
        tests = list(zip(buttons.ravel(), left.ravel(), right.ravel()))
        self.assertEqual(sorted(tests), list(product(range(6),range(4),range(4))))
        table, n = bank.library()
        self.assertEqual(cutoff, n)
        np.testing.assert_array_equal(alternate, table)

    def test_bad_layouts_and_indices(self):
        for layout in ([0,1], [1]*6, np.arange(6.0), [[0,1,2],[3,4,5]]):
            with self.assertRaises(ValueError):
                bank.build(layout)
        for i in (-1, len(bank.library()[0])):
            with self.assertRaises(IndexError):
                bank.witness(i)


if __name__ == '__main__':
    unittest.main()
