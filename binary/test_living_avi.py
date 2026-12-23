"""Dependency-free checks of the AVI fallback codec, timing and measurements."""
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

import numpy as np

import living_avi as avi


def fixture():
    a = dict(phase='Swing up', path=[[np.pi, 0.], [1., 1.], [0., 0.]],
             torque=[5., -5.], lengths=[[.4, .3], [.3, .25], [.3, .25]],
             mass=.4, attempt=1, speed=1.,
             events=[dict(step=1, kind='change', label='Rods changed without warning')])
    b = dict(phase='Hold', path=[[0., 0.], [0., .1], [0., 0.]], torque=[0., .25],
             lengths=[.3, .25], mass=.4, attempt=1, speed=.5, outcome='Settled',
             events=[dict(step=1, kind='detect', label='Prediction error triggered an alarm')])
    return avi.film.Tape(dict(dt=.02, segments=[a, b]))


class FallbackMovie(unittest.TestCase):
    def test_png_samples_and_integrity(self):
        frame = next(avi.frames(fixture()))
        payload = avi.png(frame)
        self.assertEqual(payload[:8], b'\x89PNG\r\n\x1a\n')
        pos, pieces = 8, {}
        while pos < len(payload):
            n, tag = struct.unpack_from('>I4s', payload, pos)
            data = payload[pos+8:pos+8+n]
            crc = struct.unpack_from('>I', payload, pos+8+n)[0]
            self.assertEqual(crc, zlib.crc32(tag+data))
            pieces[tag] = data
            pos += 12+n
        self.assertEqual(pieces[b'PLTE'], avi.COLORS)
        self.assertLess(frame.max(), len(avi.COLORS)//3)
        rows = np.frombuffer(zlib.decompress(pieces[b'IDAT']), np.uint8).reshape(avi.H, -1)
        np.testing.assert_array_equal(rows[:, 0], 0)
        np.testing.assert_array_equal(rows[:, 1:], frame)

    def test_index_timing_and_no_overwrite(self):
        tape = fixture()
        with tempfile.TemporaryDirectory() as d:
            movie = Path(d)/'film.avi'
            report = avi.render(tape, movie)
            raw = movie.read_bytes()
            with self.assertRaises(FileExistsError):
                avi.render(tape, movie)
            self.assertEqual(raw, movie.read_bytes())
        count = sum(item[-1] for item in tape.schedule(avi.FPS))
        self.assertEqual(count, report['frames'])
        self.assertEqual(raw[:4]+raw[8:12], b'RIFFAVI ')
        self.assertEqual(struct.unpack_from('<I', raw, 4)[0], len(raw)-8)
        origin = raw.index(b'movi')
        index = raw.rindex(b'idx1')
        self.assertEqual(index+8+count*16, len(raw))
        for j in range(count):
            name, flags, offset, length = struct.unpack_from('<4sIII', raw, index+8+j*16)
            self.assertEqual((name, flags), (b'00dc', 16))
            start = origin+offset
            self.assertEqual(raw[start:start+12], b'00dc'+struct.pack('<I', length)+b'\x89PNG')

    def test_no_outcome_or_alarm_leakage(self):
        tape = fixture()
        seg = tape.segments[-1]
        screen = avi.background()
        avi.dashboard(screen, tape, 2, seg, 'run')
        self.assertTrue((screen[300:340, avi.LEFT:] == avi.TIP).any())
        self.assertFalse((screen[300:340, avi.LEFT:] == avi.BASE).any())
        self.assertFalse((screen[346:360, avi.LEFT:] == avi.MINT).any())
        screen = avi.background()
        avi.dashboard(screen, tape, 4, seg, 'result')
        self.assertTrue((screen[300:340, avi.LEFT:] == avi.BASE).any())
        self.assertTrue((screen[346:360, avi.LEFT:] == avi.MINT).any())


if __name__ == '__main__':
    unittest.main()
