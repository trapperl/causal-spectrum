"""Verify alert timing, equal access and automatic release of the hold."""
import unittest
import numpy as np

from revisit_alert import OFF, BASE, replay
from revisit_policy import run


class AlertTests(unittest.TestCase):
    def test_exact_streak_hold_and_expiration(self):
        # All feedback on source 0 agrees, other sources always disagree.
        # Starting in round 96 the preferred source also copies the primary.
        n = 180
        d = dict(primary=np.zeros((1, n), dtype=np.int8),
                 feedback=np.zeros((1, n), dtype=np.int8),
                 reports=np.ones((1, n, 3), dtype=np.int8))
        d['reports'][:,:,0] = 0
        d['primary'][:,:96] = 1
        ids, _ = replay(d, [OFF, (12, 16)])
        self.assertTrue((ids[0,0,96:] == 0).all())
        self.assertTrue((ids[1,0,96:108] == 0).all())
        self.assertTrue((ids[1,0,108:124] != 0).all())
        self.assertEqual(ids[1,0,124], 0)
        # A single mismatch breaks this 12-out-of-12 trigger.
        d['primary'][0,107] = 1
        changed, _ = replay(d, [(12, 16)])
        self.assertTrue((changed[0,0,96:120] == 0).all())
        self.assertNotEqual(changed[0,0,120], 0)

    def test_hidden_reads_and_late_checks(self):
        rng = np.random.default_rng(1059)
        p, f = rng.integers(2, size=(2, 4, 512), dtype=np.int8)
        r = rng.integers(2, size=(4, 512, 3), dtype=np.int8)
        def stream(signal):
            return run(p, signal, lambda t,w,j: r[w,t,j], [BASE], alerts=[(9,16)])
        source, actual = stream(f)
        r[np.arange(3) != source[0,:,:,None]] ^= 1
        ids, bits = stream(f)
        np.testing.assert_array_equal(source, ids)
        np.testing.assert_array_equal(actual, bits)
        f[:,300:] ^= 1
        np.testing.assert_array_equal(stream(f)[0][:,:,:316], source[:,:,:316])

    def test_off_matches_original(self):
        rng = np.random.default_rng(1060)
        p, f = rng.integers(2, size=(2, 3, 512), dtype=np.int8)
        r = rng.integers(2, size=(3, 512, 3), dtype=np.int8)
        args = (p, f, lambda t,w,j: r[w,t,j], [BASE])
        np.testing.assert_array_equal(run(*args), run(*args, alerts=[OFF]))
        with self.assertRaises(ValueError):
            run(*args, alerts=[(12,-1)])
