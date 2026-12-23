"""Cross-check probe episodes with the physical-coordinate change verifier."""
from pathlib import Path
import unittest

import numpy as np

from change_verify import TICKS, enumerate_paths, replay, support
from defer_world import stream
from evidence_world import table
from logic_rules import load
from probe_cases import cases
from recovery_verify import key
from sense_world import SEEDS


class ProbeCasesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {seed: cases(seed) for seed in SEEDS}

    def test_includes_every_prior_switch(self):
        counts = []
        for d in self.data.values():
            self.assertEqual(d['reports'].shape, (len(d['rows']), 16, 3, 3))
            self.assertTrue((np.diff(d['rows']) > 0).all())
            misses = d['actual'] != d['apparent']
            counts.append([len(misses), d['deferred'].sum(), misses.sum(),
                           (d['deferred'] & misses).sum()])
        np.testing.assert_array_equal(np.sum(counts, axis=0), [8760, 182, 40, 34])

    def test_gate_and_candidates_in_physical_coordinates(self):
        for seed, d in self.data.items():
            lookup = key(seed)[1]
            start = stream(seed)['factors'][d['rows']] @ [4, 2, 1]
            expected = np.sort(lookup[np.column_stack([start, 7-start])], axis=1)
            np.testing.assert_array_equal(d['pair'], expected)
            np.testing.assert_array_equal(d['actual'], lookup[7-start])
            np.testing.assert_array_equal(d['gate'], d['reports'][:, -1, 0, 1])
            self.assertTrue((d['pair'] == d['apparent'][:, None]).any(1).all())
            sensor = table(seed)
            self.assertTrue((sensor[start, d['gate']] != sensor[7-start, d['gate']]).all())

    def test_matched_reports_and_forced_estimate(self):
        seed = 22
        d = self.data[seed]
        original = stream(seed)
        states = original['factors'] @ [4, 2, 1]
        initial = original['initial'][:, None]
        rows = np.flatnonzero(abs(support(seed, states, initial, 'group')[:, 0]) < 2)
        first = np.where(support(seed, states, initial, 'device')[:, 0] > 0,
                         states, 7-states)[rows]
        rng = np.random.default_rng([88302, seed, 73])
        k = rng.integers(3, 14, size=len(rows))
        changed = rng.integers(2, size=len(rows)) == 1
        np.testing.assert_array_equal(d['rows'], rows[changed])
        fixed = np.broadcast_to(states[rows, None], (len(rows), len(TICKS)))
        after = changed[:, None] & (TICKS >= k[:, None])
        fault = replay(seed, fixed, 73)
        fault[:, :, :, 2] ^= after[:, :, None]
        switched = replay(seed, np.where(after, 7-fixed, fixed), 73)
        np.testing.assert_array_equal(d['reports'], fault[changed])
        np.testing.assert_array_equal(d['reports'], switched[changed])
        policy = load(Path(__file__).with_name('change-results') / 'policy.json')
        votes = support(seed, first[changed], fault[changed], policy['unit'])
        answer, _, _, forced = enumerate_paths(votes, policy)
        proposed = first[changed]
        estimate = np.where(np.isin(forced, [1, 2]), 7-proposed, proposed)
        np.testing.assert_array_equal(d['apparent'], key(seed)[1][estimate])
        np.testing.assert_array_equal(d['deferred'], answer < 0)


if __name__ == '__main__':
    unittest.main()
