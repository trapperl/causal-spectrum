"""Regression tests for 118's post-score diagnosis."""
import json
from pathlib import Path
from unittest import TestCase

import numpy as np

import omission118 as testbed


class Omission(TestCase):
    def test_replay_unsupported_world(self):
        folder = Path(__file__).resolve().parents[1]/'results/118-pair'
        out = testbed.diagnose(json.loads((folder/'summary.json').read_bytes()))
        self.assertEqual(json.loads(json.dumps(out)), json.loads((folder/'omission.json').read_bytes()))
        self.assertEqual((out['histories_replayed'], out['origins'], out['wrong_links']), (11, 838, 0))
        self.assertEqual(out['without_transfer']['compatible'], 22)
        self.assertEqual(out['without_transfer']['wrong_links'], 0)
        self.assertEqual(out['path_errors'], [0, 0])
        self.assertEqual((out['endpoints'], out['reached']), (256, 4))

    def test_no_extra_probe_for_unique_option(self):
        value, answer = testbed.resolve({(1, 2): 7}, {}, lambda b, x: self.fail('spent a probe'))
        self.assertEqual((value, answer), (7, None))

    def test_require_witnesses(self):
        x = np.zeros((8, 48, 48), 'u1')
        with self.assertRaises(ValueError):
            testbed.plan(None, [(x, x), (x, x)], [], [((2, 3), (1, 2)), ((3, 2), (1, 2), (3, 4))],
                         [None, None])

    def test_unknown_answer_rejected(self):
        with self.assertRaises(ValueError):
            testbed.resolve({(0, -3): 0, (0, 3): 1}, dict(site=0, command=1),
                            lambda b, x: np.roll(x, 1, axis=0))
