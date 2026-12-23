"""Tests for the exploratory short-sequence screen."""
import unittest

import numpy as np

from bias_audit import WORDS, screen
from bias_policy import READ, KEEP, REVERSE
from discovery_policy import ZERO


class ShortAuditTests(unittest.TestCase):
    def test_two_panel_screen_and_matched_endings(self):
        self.assertEqual((len(WORDS), len(set(WORDS))), (121, 121))
        votes = np.zeros((121, 2), dtype=np.int8)
        votes[0, 0] = 1
        votes[WORDS.index((0, 1)), :] = 1
        default = dict(ending=[], action=KEEP)
        self.assertEqual(screen(ZERO, default, votes), ['AB'])
        self.assertEqual(screen(ZERO, dict(ending=[1, 0], action=READ), votes), [])
        hits = screen(ZERO, dict(ending=[1, 0], action=REVERSE), votes)
        self.assertEqual(len(hits), 12)
        self.assertTrue(all(w.endswith('AB') and len(w) > 2 for w in hits))

    def test_incomplete_audit_is_rejected(self):
        with self.assertRaises(ValueError):
            screen(ZERO, dict(ending=[], action=KEEP), [[0, 0]])


if __name__ == '__main__':
    unittest.main()
