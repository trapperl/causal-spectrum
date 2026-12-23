"""Small checks for the exploratory simplification of 036's proposed laws."""
from fractions import Fraction
import unittest

from unwarp_laws import reduce_degree


class Simplify(unittest.TestCase):
    def test_identify_coordinate_scale_and_sign(self):
        # 2x² + 6x(y-x²/2) + 4(y-x²/2)² and a rescaled copy.
        coeff = [2, 6, 4, -3, -4, 0, 0, 1, 0, 0, 0, 0]
        self.assertEqual(reduce_degree(coeff), ('y', Fraction(-1, 2)))
        self.assertEqual(reduce_degree([-7*i for i in coeff]), ('y', Fraction(-1, 2)))
        reverse = [4, 6, 2, 0, 0, -4, -3, 0, 0, 0, 0, 1]
        self.assertEqual(reduce_degree(reverse), ('x', Fraction(-1, 2)))

    def test_inconsistent_quartic_or_cubic(self):
        self.assertIsNone(reduce_degree([0]*12))
        self.assertIsNone(reduce_degree([2, 6, 4]+[0]*9))
        self.assertIsNone(reduce_degree([2, 6, 4, -3, -4, 0, 0, 1, 1, 0, 0, 0]))
        self.assertIsNone(reduce_degree([2, 6, 4, 3, -4, 0, 0, 1, 0, 0, 0, 0]))


if __name__ == '__main__':
    unittest.main()
