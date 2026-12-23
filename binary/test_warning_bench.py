"""Check what the warning evaluation calls a future error and a paired trial."""
import json
from hashlib import sha256
from pathlib import Path
import unittest

import numpy as np

from warning_bench import forecast, NAMES
from warning_controls import arms
from warning_world import TEST, TRAIN


class WarningBenchTests(unittest.TestCase):
    def test_forecast_uses_same_source_and_next_four_only(self):
        # Only time 117 has enough history and four mature future checks.
        readings = np.zeros((6, 138), dtype=np.int8)
        truth, ids = readings.copy(), readings.copy()
        truth[0, [117, 118]] = 1
        truth[1:, [118, 121]] = 1
        ids[2, 121] = 1
        ids[3, 96] = 1
        ids[4, 122] = 1
        alarms = np.ones_like(readings, dtype=bool)
        alarms[5, 117] = False
        self.assertEqual(forecast(ids, readings, truth, alarms),
                         dict(eligible=4, future_failures=3, warned=3, warned_failures=2))

    def test_held_out_counts_and_matched_controls(self):
        root = Path(__file__).parent/'warning-results'
        raw = (root/'model.json').read_bytes()
        model = json.loads(raw)
        scores = json.loads((root/'evaluation.json').read_text())
        controls = json.loads((root/'controls.json').read_text())
        self.assertEqual(sha256(raw).hexdigest(), scores['model_sha256'])
        self.assertEqual(scores['aggregate_conditions'], list(TRAIN[1:]))
        self.assertEqual(set(scores['results']), set(TEST))
        n = scores['streams']
        for size in (16, 256):
            combined = scores['aggregate'][str(size)]
            self.assertEqual(combined['n'], n*size*(len(TRAIN)-1))
            for method in NAMES:
                count = sum(scores['results'][k]['bands'][f'0:{size}']['correct'][method]
                            for k in TRAIN[1:])
                self.assertEqual(count, combined['correct'][method])
            for c in combined['comparisons'].values():
                self.assertEqual(c['wins'] + c['ties'] + c['losses'], n)
        plans = arms(model['refined']['chosen'])
        self.assertEqual(plans['learned'][1], plans['old_same_hold'][1])
        self.assertEqual(plans['original'][1], plans['new_old_hold'][1])
        for k in TEST:
            base = scores['results'][k]['bands']['0:256']['correct']
            tally = controls['results'][k]['correct']
            self.assertEqual(set(tally), set(plans))
            self.assertEqual(tally['learned'], base['learned'])
            self.assertEqual(tally['original'], base['old_rule'])
        for name in plans:
            self.assertEqual(controls['aggregate']['correct'][name],
                sum(controls['results'][k]['correct'][name] for k in TRAIN[1:]))


if __name__ == '__main__':
    unittest.main()
