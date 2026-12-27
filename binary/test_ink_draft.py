"""Independent checks of the integer drawing constraint solver."""
from itertools import product
import unittest

if __package__:
    from .ink_draft import Drafter
else:
    from ink_draft import Drafter


def part(mask, codes, tree=0):
    return dict(mask=mask, rows=[[[v, 1] for v in row] for row in codes], tree=tree)


class JointDrafts(unittest.TestCase):
    def test_unanimity_and_holes(self):
        top = 1 << 783
        d = Drafter([part(1, [[1]]), part(top, [[0], [top]], [1, 0, 1])])
        self.assertEqual(d.draw(0, 0), (top + 1, dict(
            branches=0, backtracks=0, forced=2, exhausted=0)))
        self.assertFalse(d.valid(top + 3))
        self.assertFalse(d.valid(1))

    def test_overlapping_parts_and_no_candidate(self):
        shared = part(3, [[0, 3]])
        page, _ = Drafter([shared, part(6, [[2]])]).draw(0, 0)
        self.assertEqual(page, 3)
        page, stats = Drafter([shared, part(6, [[2]]), part(1, [[0]])]).draw(1)
        self.assertIsNone(page)
        self.assertEqual(stats['exhausted'], 0)

    def test_seed_determinism_and_no_automatic_completion(self):
        d = Drafter([dict(mask=3, rows=[[[0, 1], [3, 4]]], tree=0)])
        self.assertEqual(d.draw(9, 0), (None, dict(
            branches=0, backtracks=0, forced=0, exhausted=1)))
        self.assertEqual({d.draw(i)[0] for i in range(32)}, {0, 3})
        self.assertEqual(d.draw(91), d.draw(91))
        self.assertEqual(d.draw(91)[1]['forced'], 1)

    def test_backtrack_on_joint_conflict(self):
        # Bits 2, 4 must both equal bit 1. Their product excludes bit 1.
        # A failed first guess requires rolling back the entire propagation.
        d = Drafter([part(1, [[0, 1], [0]], [6, 0, 1]),
                     part(2, [[0], [2]], [1, 0, 1]),
                     part(4, [[0], [4]], [1, 0, 1])])
        trials = [d.draw(i) for i in range(32)]
        self.assertEqual({page for page, _ in trials}, {0})
        bad = next(i for i, (_, s) in enumerate(trials) if s['backtracks'])
        page, stats = d.draw(bad, 1)
        self.assertIsNone(page)
        self.assertEqual(stats['exhausted'], 1)
        self.assertEqual(d.draw(bad, 2)[0], 0)

    def test_contraposition_and_partial_conjunction(self):
        # The only spelling allowed for bit 4 requires a false product.
        d = Drafter([part(1, [[1]]), part(2, [[0, 2]]),
                     part(4, [[4], [0]], [3, 0, 1]), part(4, [[4]])])
        self.assertEqual(d.draw(3, 0)[0], 5)
        for fixed, expected in [(0, 2), (1, 7)]:
            d = Drafter([part(3, [[fixed + 2]]), part(4, [[0], [4]], [3, 0, 1])])
            self.assertEqual(d.draw(2, 0)[0], expected)

    def test_impossible_cycle(self):
        d = Drafter([part(1, [[1], [0]], [2, 0, 1]),
                     part(2, [[0], [2]], [1, 0, 1])])
        page, stats = d.draw(7)
        self.assertIsNone(page)
        self.assertEqual(stats, dict(branches=2, backtracks=2, forced=0, exhausted=0))

    def test_small_complete_table_oracle(self):
        # For each truth table of a two-bit input, combine with both
        # positive and negative feedback. Enumerate all eight possible pages.
        for rows in product(range(2), repeat=4):
            q = [2, [4, rows[0], rows[1]], [4, rows[2], rows[3]]]
            for a, b in product(range(2), repeat=2):
                d = Drafter([part(1, [[0], [1]], q),
                             part(2, [[0], [2]], [1, a, 1-a]),
                             part(4, [[0], [4]], [3, b, 1-b])])
                expected = {x + 2*y + 4*z for x, y, z in product(range(2), repeat=3)
                            if x == rows[2*y+z] and y == x ^ a and z == (x & y) ^ b}
                self.assertEqual({v for v in range(8) if d.valid(v)}, expected)
                page, stats = d.draw(17)
                self.assertFalse(stats['exhausted'])
                self.assertIn(page, expected or {None})

    def test_reject_malformed_evidence(self):
        for wrong in [part(3, [[4]]), part(1, [[0]], [1, 0, 0]),
                      part(1, [[1]], [2, 0, 0]), part(1, [[1]], 1),
                      part(1, [[]]), part(1, [[1, 1]]),
                      dict(mask=1, rows=[[[0, True]]], tree=0)]:
            with self.assertRaises(ValueError):
                Drafter([wrong])

    def test_role_bit_compaction_and_physical_validation(self):
        flag = 1 << 50000
        d = Drafter([part(7, [[0, 1, 2, 4]]),
                     part(24, [[0, 16], [8, 24]], [flag, 0, 1])],
                    signals={flag: (0, [1, 2])})
        self.assertEqual(d.cover, 31)
        self.assertFalse(d.valid(9 | flag))
        valid = {0, 9, 10, 4, 16, 25, 26, 20}
        self.assertEqual({v for v in range(32) if d.valid(v)}, valid)
        for seed in range(12):
            page, stats = d.draw(seed)
            self.assertIn(page, valid)
            self.assertEqual(stats['flag_branches'], 1)
            self.assertEqual(stats['forced'], 3)

    def test_roles_trigger_joint_questions_and_contradictions(self):
        f, g = 1 << 784, 1 << 899
        signals = {f: (0, [1, 2]), g: (1, [0])}
        records = [part(3, [[2]]), part(4, [[0]]),
                   part(8, [[0], [8]], [f | g, 0, 1])]
        d = Drafter(records, signals=signals)
        self.assertEqual(d.draw(0, 0)[0], 10)
        self.assertEqual(d.draw(0, 0)[1]['forced'], 4)
        self.assertFalse(d.valid(2))
        clash = Drafter(records + [part(8, [[0]])], signals=signals)
        self.assertIsNone(clash.draw(0)[0])

    def test_invalid_or_hidden_role(self):
        f = 1 << 800
        records = [part(3, [[0, 2]]), part(4, [[0], [4]], [f, 0, 1])]
        for bad in [None, {}, {1: (0, [0])}, {f: (2, [0])}, {f: (1, [4])},
                    {f: (0, [4])}, {f: (True, [0])}, {f | 1: (0, [0])}]:
            with self.assertRaises(ValueError):
                Drafter(records, signals=bad)
        with self.assertRaises(ValueError):
            Drafter([part(5, [[0, 1]]), records[1]], signals={f: (0, [1])})
