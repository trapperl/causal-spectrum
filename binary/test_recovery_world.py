"""Check the scoring key and paired interventions independently of the learner."""
import unittest

import numpy as np

from recovery_world import STEPS, make_stream, wiring
from sense_world import SPLITS, channels


class RecoveryWorldTests(unittest.TestCase):
    def test_key_and_intervention(self):
        wire = channels(11)
        v, a, t = [wire[k][0] for k in ('vision', 'audio', 'touch')]
        seen = set()
        for split, (groups, frames, _, _) in SPLITS.items():
            stream = make_stream(11, split)
            x, clean, damaged = (stream[k] for k in ('initial', 'clean', 'damaged'))
            rows = np.arange(8 * groups)
            self.assertEqual(x.shape, (len(rows), frames, 9))
            self.assertEqual(clean.shape, (len(rows), STEPS, 9))
            self.assertFalse(clean[:, :, wire['vision'] + wire['audio']].any())
            self.assertTrue(np.isin(clean[:, :, wire['touch']], [1, 2]).all())
            histories = {row.tobytes() for row in clean}
            self.assertEqual(len(histories), len(rows))
            self.assertTrue(seen.isdisjoint(histories))
            seen.update(histories)
            when = stream['when']
            self.assertEqual(set(when), set(range(4, 16)))
            delta = np.zeros_like(clean, dtype=bool)
            delta[rows, when, t] = True
            np.testing.assert_array_equal(clean != damaged, delta)
            self.assertTrue((clean[delta] + damaged[delta] == 3).all())

            # Derive the state from the events alone, including taps before the light.
            last = -1 - (x[:, ::-1, a] > 0).argmax(1)
            lane, tone = x[:, -1, v] - 1, x[rows, last, a] - 1
            parity = np.bitwise_xor.reduce(x[:, :, t] - (x[:, :, t] > 0), axis=1)
            for tick in range(STEPS):
                parity ^= clean[:, tick, t] - 1
                np.testing.assert_array_equal(stream['truth'][:, tick],
                                              np.column_stack([lane, tone, parity]))

    def test_readings_and_coupled_noise(self):
        seed = 22
        zero, some, all_bad = [make_stream(seed, 'fresh', p) for p in (0, 10, 100)]
        for k in zero.keys() - {'bits'}:
            np.testing.assert_array_equal(zero[k], some[k])
            np.testing.assert_array_equal(zero[k], all_bad[k])
        checks = wiring(seed)
        self.assertEqual(sorted(m for m, _ in checks), [0, 0, 3, 5, 6])
        self.assertEqual(set(np.unique(zero['sensors'])), set(range(5)))
        for name in ('bits', 'sensors'):
            self.assertEqual(zero[name].dtype, np.uint8)
            self.assertEqual(zero[name].shape, zero['truth'].shape[:2])
        for j, (mask, inverse) in enumerate(checks):
            take = zero['sensors'] == j
            reference = zero['bits'][take]
            if mask:
                states = zero['truth'][take]
                keys = [i for i in range(3) if mask & (4 >> i)]
                expected = states[:, keys].sum(axis=1) % 2
                np.testing.assert_array_equal(reference, expected ^ inverse)
                np.testing.assert_array_equal(all_bad['bits'][take], 1 - reference)
                errors = (some['bits'][take] != reference).sum()
                self.assertTrue(7 * len(reference) < 100 * errors < 13 * len(reference))
            else:
                np.testing.assert_array_equal(some['bits'][take], reference)
                np.testing.assert_array_equal(all_bad['bits'][take], reference)
                self.assertEqual(set(reference), {0, 1})

    def test_invalid_noise(self):
        for noise in (-1, 101, 0.5, True):
            with self.assertRaises(ValueError):
                make_stream(11, 'train', noise)


if __name__ == '__main__':
    unittest.main()
