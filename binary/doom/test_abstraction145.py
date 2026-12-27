"""Keep sensor coarsening distinct from outcome-equivalent class sharing."""

import unittest

from binary.abstraction145 import compare, compress
from binary.transfer145 import TRAIN, TEST


class AbstractionTests(unittest.TestCase):
    def test_all_resolutions_use_the_same_training_and_test_horizons(self):
        self.assertEqual(compress((0, 1, 5, 255), 4), (0, 0, 4, 252))
        rows = compare()
        self.assertEqual(len(rows), 8)
        last = TRAIN
        for width in (1, 4, 8, 16):
            full, goal = (rows[key+str(width)] for key in ("trajectory_", "goal_"))
            self.assertEqual(full["contexts"], goal["contexts"])
            self.assertLessEqual(full["contexts"], last)
            self.assertLessEqual(goal["classes"], full["classes"])
            for result in (full, goal):
                self.assertEqual(result["rows"], TRAIN*3)
                self.assertEqual(result["merged"]+result["classes"], result["contexts"])
                self.assertTrue(0 <= result["weaker"] <= TEST and 0 <= result["normal"] <= TEST)
            last = full["contexts"]


if __name__ == "__main__":
    unittest.main()
