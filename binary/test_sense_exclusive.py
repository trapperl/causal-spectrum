"""Check alternatives using only anonymous samples, then test a saved model."""
from pathlib import Path
import unittest

import numpy as np

from logic_rules import load
from sense_bytes import describe, encode
from sense_exclusive import joined, propose
from sense_memory import predict
from sense_transfer import changed
from sense_world import make, make_raw, targets


class AlternativeTests(unittest.TestCase):
    def test_training_exclusion_and_possible_overlap_in_time(self):
        # Columns 0 and 1 are alternatives. Column 2 shares neither time window.
        # Column 3 fires together with both 0 and 1 across training examples.
        x = np.array([[[6,0,0,8], [0,0,7,0]],
                      [[0,9,0,8], [0,0,6,0]]], dtype=np.int8)
        front = describe(x)
        self.assertEqual(propose(x,front), [[0,1]])
        np.testing.assert_array_equal(joined(x,front,[]), encode(front,x))
        np.testing.assert_array_equal(joined(x,front,[[0,1]])[:,:,-1], [[1,0],[2,0]])
        # If the old exclusion breaks, a simultaneous pair supplies no event.
        x[0,0,1] = 6
        self.assertEqual(joined(x,front,[[0,1]])[0,0,-1], 0)
        self.assertEqual(propose(x,front), [])

    def test_frozen_example(self):
        file = Path(__file__).with_name('sense-results') / 'exclusive-11.json'
        saved = load(file)
        training, _, _ = make_raw(11,'train')
        self.assertEqual(describe(training), saved['front'])
        self.assertEqual(propose(training,saved['front']), saved['pairs'])
        x, f, _ = make(11,'challenge')
        raw, _, _ = make_raw(11,'challenge')
        z = joined(raw,saved['front'],saved['pairs'])
        y = changed(11,x)
        self.assertTrue((y != targets(f)).any())
        for name in ('enhanced_reverse', 'enhanced_approx'):
            np.testing.assert_array_equal(predict(saved['models'][name],z), y)
        np.testing.assert_array_equal(predict(saved['models']['enhanced_standard'],z), targets(f))
        unchanged = predict(saved['models']['original_reverse'],encode(saved['front'],raw))
        self.assertTrue((unchanged == -1).all())


if __name__ == '__main__':
    unittest.main()
