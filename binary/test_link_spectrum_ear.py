import json
import unittest

import numpy as np

import link_spectrum_ear as ear


class EarTests(unittest.TestCase):
    def setUp(self):
        # Lag and channel change together and independently. No rig imports.
        self.x = np.zeros((5, 2, 160), dtype=np.int8)
        self.x[0, 0, ::2] = self.x[1, 1, ::2] = 40
        self.x[2, 0, ::3] = self.x[3, 1, ::3] = 40
        self.y = np.array([[6, -12], [-6, 12], [1, -20], [-1, 20], [0, 0]], 'i8')

    def test_binary_witnesses_and_empirical_sharing(self):
        m = ear.fit(self.x, self.y)
        self.assertTrue(np.array_equal(m.predict(self.x), self.y))
        self.assertTrue(np.array_equal(m.predict(self.x, representative=True), self.y))
        log = m.audit()
        json.dumps(log)
        self.assertGreater(log['merged'], 0)
        for split in log['splits']:
            self.assertGreater(split['contrast'][0], 0)
            self.assertEqual(split['incomplete'], 0)
        self.assertEqual(m.predict(self.x[:0]).shape, (0, 2))

    def test_identical_audio_cannot_identify_cause(self):
        repeated = np.stack([self.x[0], self.x[0]])
        m = ear.fit(repeated, np.stack([self.y[0], self.y[-1]]))
        self.assertFalse(m.predict(repeated).any())
        self.assertEqual(m.audit()['splits'], [])

    def test_integer_input_validation_and_quiet(self):
        m = ear.fit(self.x, np.zeros_like(self.y))
        self.assertFalse(m.predict(self.x).any())
        self.assertEqual(m.predict(self.x).dtype, np.int64)
        with self.assertRaises(ValueError):
            m.predict(self.x.astype(np.uint8))
        with self.assertRaises(ValueError):
            ear.fit(self.x, self.y[:, 0])
        with self.assertRaises(ValueError):
            ear.fit(self.x, self.y * (1 << 20))


if __name__ == '__main__':
    unittest.main()
