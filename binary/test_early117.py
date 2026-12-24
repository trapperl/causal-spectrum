"""Tests for the post-score extension. Keep the 117 protocol unchanged."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

import early117


class Early(TestCase):
    def test_detect_three_potential_senders(self):
        v = SimpleNamespace(x=np.array([[1, 1, 1, 0, 0, 0]]))
        targets = np.array([[[3, 4], [3, 5], [3, 3], [0, 1], [0, 1], [0, 1]]])
        model = SimpleNamespace(targets=targets)
        self.assertEqual(early117.eligible([v], model), [3])
        with self.assertRaises(ValueError):
            early117.propose([v], model, 0)
        # A fixed route contributes a single sender even with repeated indices.
        targets[0, 0] = [4, 4]
        self.assertEqual(early117.eligible([v], model), [2])

    def test_single_reused_case(self):
        root = Path(__file__).resolve().parents[1]/'results/117-groups'
        result = early117.diagnose(json.loads((root/'summary.json').read_bytes()))
        self.assertEqual(result, json.loads((root/'early.json').read_bytes()))
        self.assertEqual(result['bits'], result['sites']-result['rank'])
        self.assertEqual(result['connected'], [[1344, 1356, 1368, 1380]])
        self.assertEqual(result['grains'], result['bits'])
        self.assertEqual(result['guaranteed'], 779)

