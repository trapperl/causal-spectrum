"""Tests of anonymous signed-byte features, independent of the world generator."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

import sense_bytes as front


class SignedByteTests(unittest.TestCase):
    def test_all_byte_values(self):
        x = np.arange(-128, 128, dtype=np.int16).astype(np.int8).reshape(1, 256, 1)
        active, sign = front.unpack(x)
        # Discarding the low two bits leaves 000000 for 0..3 and 111111 for -4..-1.
        np.testing.assert_array_equal(active, (x < -4) | (x > 3))
        np.testing.assert_array_equal(sign, x < 0)
        result = front.encode(front.describe(x), x)
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result, np.where(active, 1 + (x < 0), 0))

    def test_unknown_polarity_and_anonymous_columns(self):
        # Two square waves and their inverses. Every nonzero sample alone
        # has the same sign histogram across the two tones.
        low = [8, 8, -8, -8] * 2
        high = [8, -8] * 4
        waves = np.array([low, high], dtype=np.int8)
        samples = np.vstack([waves, -waves, np.zeros_like(waves[:1])])
        expected = np.array([1, 2, 1, 2, 0], dtype=np.uint8)
        rng = np.random.default_rng(317)
        # Insert an unrelated stream gated at different times. No sense map
        # or labels enter either function, even after randomizing coordinates.
        mix = np.column_stack([samples, np.array([7, 0, 0, -7, 0], dtype=np.int8)])
        for _ in range(8):
            x = mix[:, rng.permutation(mix.shape[1])][None, ...]
            model = front.describe(x)
            features = front.encode(model, x)[0]
            matching = (features == expected[:, None]).all(0)
            self.assertEqual(int(matching.sum()), 1)
            self.assertEqual(len(model['tests'][matching.argmax()]), 2)
            solo = front.describe(x, pairs=False)
            each = front.encode(solo, x)[0]
            self.assertFalse((each == expected[:, None]).all(0).any())
            self.assertTrue(all(len(cols) == 1 for cols in solo['tests']))

    def test_train_only_selection_and_pair_activity(self):
        # Same active frames but independent signs, an exact duplicate,
        # and a silent byte. The last two should add no tests.
        train = np.array([[[8, 8, 8, 0], [-8, 8, -8, 0],
                           [8, -8, 8, 0], [-8, -8, -8, 0]]], dtype=np.int8)
        model = front.describe(train)
        self.assertEqual(model['clusters'], [[0, 1, 2], [3]])
        self.assertIn([0, 1], model['tests'])
        self.assertFalse(any(cols == [2] or 3 in cols for cols in model['tests']))
        frozen = deepcopy(model)
        # The new batch breaks synchrony and introduces activity in a
        # previously silent sample. No new tests or groups may be fitted.
        heldout = np.array([[[8, 0, -8, 8], [0, -8, -8, -8], [-8, 8, 0, 8]]], dtype=np.int8)
        with patch.object(front, 'describe', side_effect=AssertionError('refit')):
            encoded = front.encode(model, heldout)
            partial = front.encode(model, heldout[:, :1])
        self.assertEqual(frozen, model)
        self.assertEqual(encoded.shape, (1, 3, len(frozen['tests'])))
        np.testing.assert_array_equal(partial, encoded[:, :1])
        np.testing.assert_array_equal(encoded[0, :, model['tests'].index([0, 1])], [0, 0, 2])

    def test_bad_samples(self):
        x = np.ones((2, 3, 4), dtype=np.int8)
        for bad in (x[:0], x[0], x.astype(np.uint8), x.astype(float)):
            with self.assertRaises(ValueError):
                front.describe(bad)
        with self.assertRaises(ValueError):
            front.encode(front.describe(x), x[:, :, :2])


if __name__ == '__main__':
    unittest.main()
