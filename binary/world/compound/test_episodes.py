"""Schedule and truth fixtures. No study worlds or audit seeds."""
import unittest
from collections import Counter

from episodes import _block, _response, _selected, _stream


class Schedule(unittest.TestCase):
    def test_integer_response_table(self):
        for u in range(16):
            bits = tuple(int(c) for c in format(u, '04b')[::-1])
            left = int(bits[0] != bits[1])
            right = int(bits[2] != bits[3])
            self.assertEqual(tuple(_response(u, k) for k in range(7)),
                             bits + (left, right, int(left and right)))

    def test_disjoint_spelling_ranks(self):
        for d in (0, 1):
            for level, copies in [(1, 1), (2, 8), (3, 16)]:
                first, second = (_block(level, phase, d) for phase in (False, True))
                for rows in (first, second):
                    self.assertEqual(len(rows), 256)
                    self.assertEqual(set(Counter(rows).values()), {copies})
                if level == 1:
                    self.assertEqual(set(first), set(second))
                else:
                    self.assertFalse(set(first) & set(second))
                    self.assertEqual({rank for _, rank in first}, {0, 1})
                    self.assertEqual({rank for _, rank in second}, {2, 3})

    def test_unseen_combinations(self):
        for d in (0, 1):
            exposed = {u for u, _ in _block(3, False, d)}
            held = set(range(16)) - exposed
            for subset in (exposed, held):
                self.assertEqual(len(subset), 8)
                pairs = Counter((_response(u, 4), _response(u, 5)) for u in subset)
                self.assertEqual(sorted(pairs.values()), [2, 2, 2, 2])
            for u in range(16):
                self.assertEqual(u in exposed, _selected(u, d))
                self.assertEqual(u in held, _selected(u, 1-d))

    def test_invalid_arguments(self):
        for index in (-1, 16):
            with self.assertRaises(ValueError):
                _stream(0, index, False)
        with self.assertRaises(ValueError):
            _stream(-1, 0, False)


if __name__ == '__main__':
    unittest.main()
