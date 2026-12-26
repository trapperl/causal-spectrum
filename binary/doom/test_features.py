"""Synthetic sensor packets. No game, WAD or saved demonstrations required."""
import unittest

import numpy as np

if __package__:
    from .features import Encoder
else:
    from features import Encoder


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.pcm = np.zeros((2520, 2), dtype=np.int16)

    def test_ternary_and_landmark(self):
        for mode in ('grid', 'flat'):
            e = Encoder(vision=mode)
            frame = self.frame.copy()
            first = e.push(frame, self.pcm, ())
            signature = e.signature
            self.assertTrue(signature)
            hash(signature)
            self.assertEqual(first[20:30], (0,) * 10)
            frame[96:] = 255
            e.push(frame, None, ('ATTACK',))
            self.assertEqual(signature, e.signature)
            frame[:96] = 255
            last = e.push(frame, None, ('USE',))
            self.assertNotEqual(signature, e.signature)
            # 96 rows cover half the grid crop and 40% of the full byte stream.
            changed = 5 if mode == 'grid' else 4
            self.assertEqual(last[20:30], (2,) * changed + (0,) * (10 - changed))
            for features in [first, last]:
                self.assertIsInstance(features, tuple)
                self.assertEqual(len(features), 64)
                self.assertTrue(all(type(x) is int and 0 <= x <= 2 for x in features))

    def test_grid_locations_saturated_colors_and_reused_buffers(self):
        e = Encoder()
        e.push(self.frame, None, ())
        self.frame[0:96, :64, 0] = 255
        self.frame[96:192, -64:, 2] = 255
        x = e.push(self.frame, None, ())
        self.assertEqual(x[20:30], (2,) + (0,)*8 + (2,))
        self.assertEqual(x[30:40], (2,) + (1,)*8 + (0,))
        self.assertEqual(e.push(self.frame, None, ())[20:30], (0,)*10)

    def test_overflow_stereo_and_onsets(self):
        e = Encoder()
        quiet = e.push(self.frame, self.pcm, ())
        self.assertEqual(quiet[40:45], (1, 0, 0, 1, 1))
        self.assertFalse(e.cue)
        self.pcm[-630:, 0] = -32768
        left = e.push(self.frame, self.pcm, ())
        self.assertEqual(left[40:50], (1, 2, 0, 0, 2, 0, 0, 0, 2, 2))
        self.assertIn('left', e.cue)
        right = e.push(self.frame, self.pcm[:, ::-1], ())
        self.assertEqual(right[41:45], (0, 2, 2, 1))
        self.assertIn('right', e.cue)
        self.pcm[::2] = (-32768, 32767)
        self.pcm[1::2] = (32767, -32768)
        extreme = e.push(self.frame, self.pcm, ())
        self.assertEqual(extreme[41:44], (2, 2, 1))
        self.assertEqual(extreme[50:52], (2, 2))
        self.assertEqual(e.push(self.frame, self.pcm * 0, ())[44], 0)

    def test_missing_is_distinct_and_breaks_change_comparison(self):
        e = Encoder()
        quiet = e.push(self.frame, self.pcm, ())
        missing = e.push(self.frame, None, ())
        self.assertNotEqual(missing[40:52], quiet[40:52])
        self.assertEqual(missing[40:52], (0,) * 12)
        self.assertEqual(e.cue, '')
        self.pcm[:, 1] = 1000
        self.assertEqual(e.push(self.frame, self.pcm, ())[44], 1)

    def test_ablation_has_no_indirect_sensor_path(self):
        a = Encoder(vision='none', audio=False)
        b = Encoder(vision='none', audio=False)
        self.pcm[:, 0] = 3000
        for buttons in [(), ('MOVE_FORWARD',), ('USE',)]:
            x = a.push(self.frame, self.pcm, buttons)
            self.assertEqual(x, b.push(None, None, buttons))
            self.assertEqual(x[:52], (0,) * 52)
            self.assertEqual(x[58:60], (0, 0))
            self.assertEqual(a.signature, ())
            self.assertEqual(a.cue, '')

    def test_recent_controls_timing_and_expiry(self):
        e, fast = Encoder(), Encoder(slow=False)
        self.pcm[:, 0] = 3000
        commands = ('MOVE_FORWARD', 'TURN_RIGHT', 'MOVE_LEFT', 'ATTACK', 'USE')
        for age in range(9):
            keys = commands if age == 0 else ()
            audio = self.pcm if age == 0 else None
            x = e.push(self.frame, audio, keys)
            self.assertEqual(fast.push(self.frame, audio, keys), x[:58] + (0,) * 6)
            if age == 0:
                self.assertEqual(x[52:58], (1, 2, 1, 1, 1, 0))
            if age < 8:
                self.assertEqual(x[58:61], (0, int(age >= 2), 2))
                self.assertEqual(x[-2:], (1, 1))
        self.assertEqual(x[57:], (2, 1, 2, 1, 0, 0, 0))
        self.assertEqual(Encoder().push(self.frame, None, ())[57], 0)

    def test_bad_packets_rejected_before_state_change(self):
        e = Encoder()
        with self.assertRaises(ValueError):
            Encoder(vision='spatial')
        with self.assertRaises(ValueError):
            e.push(self.frame[:-1], self.pcm, ())
        with self.assertRaises(ValueError):
            e.push(self.frame, self.pcm.T, ())
        with self.assertRaises(ValueError):
            e.push(self.frame, self.pcm.astype(np.int32), ())
        self.frame.fill(255)
        self.assertEqual(e.push(self.frame, self.pcm, ()),
                         Encoder().push(self.frame, self.pcm, ()))


if __name__ == '__main__':
    unittest.main()
