"""Synthetic fixtures for source/fold identity, horizons and optional text."""
from types import SimpleNamespace
import unittest

import numpy as np
import memory
import schedule175 as s


class Schedule(unittest.TestCase):
    def test_cycle(self):
        for n in (1200, 1201, 3807, 10000):
            seen = {}
            for i in range((n+s.N-1)//s.N + 1):
                rows = s.sources(i, n)
                self.assertEqual(len(set(rows)), 1200)
                for slot, source in enumerate(rows):
                    self.assertEqual(seen.setdefault(source, slot), slot)
            self.assertEqual(set(seen), set(range(n)))
        self.assertEqual(s.steps(0, 0), 512)
        self.assertEqual(s.steps(1, 0), s.steps(0, 150))
        self.assertEqual(s.steps(1, 0), 14912)

    def test_optional_caption(self):
        tape = SimpleNamespace(train_count=1200, captions=[b'']*1200+[b'dev'])
        selected = s.calibration(tape)
        self.assertEqual(len(set(selected)), 128)
        self.assertLess(max(selected), 1200)
        tape.captions[18] = b'words'
        self.assertIn(18, s.calibration(tape))
        blank = np.zeros((128, 3, 128))
        with self.assertRaises(ValueError):
            memory.Probes(blank)
        p = memory.Probes(blank, allow_no_text=True)
        np.testing.assert_array_equal(p.bits(2, blank[:, 2]), 0)

    def test_batches(self):
        rec = (np.broadcast_to(np.arange(55, dtype=np.uint8)[:, None, None, None],
                               (55, 96, 96, 3)), np.zeros((55, 2000), np.int16),
               np.zeros(256, np.int64))
        starts = {h: set() for h in s.data.HORIZONS}
        for h, j, (x, a, t, horizon, y, future) in s.batches([rec]*8, 0, 0):
            self.assertEqual(x.shape, (8, 16, 3, 96, 96))
            self.assertEqual(a.shape, (8, 16, 2000))
            start, end = [round(float((v+1)*127.5)) for v in (x[0,0,0,0,0], y[0,0,0,0])]
            self.assertEqual(end-start, 15+h)
            self.assertEqual(j, len(starts[h]))
            starts[h].add(start)
        self.assertTrue(all(len(sites) == 24 for sites in starts.values()))


if __name__ == '__main__':
    unittest.main()
