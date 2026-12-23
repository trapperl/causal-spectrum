"""Check real recurrence endpoints and paired counterexamples."""
import unittest

import numpy as np

from evidence_inputs import histories, matched
from recovery_model import codes
from recovery_train import checkpoint
from sense_memory import readout
from sense_world import SEEDS, targets


class EvidenceInputsTests(unittest.TestCase):
    def test_previous_results(self):
        counts = np.zeros(4, dtype=int)
        for seed in SEEDS:
            model = checkpoint(seed)
            data = histories(seed)
            ref = data['reference']
            self.assertEqual(data['factors'].shape, (1024, 3))
            self.assertEqual(data['factors'].dtype, np.uint8)
            for name in ('clean', 'tap', 'double', 'reference'):
                self.assertEqual(data[name].shape, (1024, 11))
                self.assertEqual(data[name].dtype, np.uint8)
            np.testing.assert_array_equal(readout(model, ref), targets(data['factors']))
            delta = codes(model, ref) ^ codes(model, data['double'])
            counts += [len(ref), (data['tap'] == ref).all(1).sum(),
                       (data['double'] == ref).all(1).sum(), (delta == 7).sum()]
        np.testing.assert_array_equal(counts, [5120, 5110, 0, 5111])

    def test_matched_complements(self):
        data = matched(11)
        model = checkpoint(11)
        actual, inverted = data['memory'], data['flipped']
        self.assertEqual(actual.shape, (512, 11))
        self.assertEqual(inverted.shape, actual.shape)
        np.testing.assert_array_equal(codes(model, actual) ^ 7, codes(model, inverted))
        np.testing.assert_array_equal(readout(model, actual), targets(data['factors']))
        np.testing.assert_array_equal(readout(model, inverted), targets(1 - data['factors']))
        # Every opposite state occurs naturally in another pristine episode.
        self.assertEqual(set(map(bytes, actual)), set(map(bytes, inverted)))


if __name__ == '__main__':
    unittest.main()
