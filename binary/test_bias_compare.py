"""Compare reference counts and winner identities without a GPU."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from bias_compare import compare


class ComparisonTests(unittest.TestCase):
    def test_smoke_checks_and_mismatched_results(self):
        ref = json.loads((Path(__file__).parent/'bias-results'/'smoke.json').read_text())
        trial = deepcopy(ref)
        self.assertEqual(compare(ref, trial), 1536)
        trial['settings']['device'] = 'cuda'
        with self.assertRaises(ValueError):
            compare(ref, trial)
        for d in [trial['totals'], trial['runs']['120']]:
            for group in d.values():
                for row in group.values():
                    row['cpu_gpu_checks'] = row['episodes']
        self.assertEqual(compare(ref, trial), 1536)
        for field in ('fit_errors', 'winner_sha256'):
            broken = deepcopy(trial)
            broken['runs']['120']['noisy']['all'][field] = None
            with self.assertRaises(ValueError):
                compare(ref, broken)


if __name__ == '__main__':
    unittest.main()
