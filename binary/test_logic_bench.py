"""Checks on the complete learning and prediction protocol."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from logic_bench import (ACTIONS, DISTRACTORS, FULL, SIZES, WIDTH, fingerprint, fresh,
                         limits, paths, sensors, simulate, split, step)
from logic_replay import replay
from logic_rules import fit, load, save
from logic_verify import dependencies, independent


class BenchTests(unittest.TestCase):
    def test_unseen_start_states_and_rollout(self):
        seed = 11
        train, test = split(seed)
        rng = np.random.default_rng(86)
        bank = [fit(sensors(seed, a, True), step(seed, train, a)) for a in range(ACTIONS)]
        saved = Path(__file__).parent/'logic-results'/f'{seed}-{FULL}.json'
        self.assertEqual(bank, load(saved))
        actions = np.tile(paths(seed, 16), (2,1))
        noise = rng.integers(2, size=(16, len(test), DISTRACTORS), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/'rules.json'
            save(file, bank)
            self.assertEqual(fingerprint(load(file)), fingerprint(bank))
            memory = replay(bank, test, actions[:, :8], noise[:8])
            pred = fresh(file, memory, actions[:, 8:], noise[8:])
        np.testing.assert_array_equal(pred, simulate(seed, test, actions))
        self.assertTrue(set(map(tuple, train)).isdisjoint(map(tuple, pred)))
        self.assertEqual(dependencies(bank, seed, 1), {1:16,2:4,3:12})
        for a in range(ACTIONS):
            row = sensors(seed,a,False)
            np.testing.assert_array_equal(independent(bank[a],row),step(seed,test,a))

    def test_documented_boundaries(self):
        self.assertEqual(limits(), dict(unseen_rows=16, unseen_abstained=16,
                                       beyond_limit_rows=64, beyond_limit_abstained=64))

    def test_counts(self):
        root = Path(__file__).parent/'logic-results'
        report = json.loads((root/'logic.json').read_text())
        stress = json.loads((root/'stress.json').read_text())
        for key in ('sequences', 'one_step'):
            for name, r in report[key].items():
                for field, value in r.items():
                    self.assertEqual(value, sum(s[key][name][field] for s in report['seeds']))
        for table in (report['sequences'], report['one_step'], stress['overall']):
            for row in table.values():
                self.assertEqual(row['exact']+row['wrong']+row['withheld'], row['states'])
                self.assertEqual(row['bits'], WIDTH*row['states'])
                self.assertEqual(row['bits'],row['right_bits']+row['wrong_bits']+row['unknown_bits'])
        for n in SIZES:
            self.assertEqual(report['one_step'][f'exact_{n}']['states'], 2560)
        self.assertEqual(report['sequences']['resumed'], report['sequences']['16'])


if __name__ == '__main__':
    unittest.main()
