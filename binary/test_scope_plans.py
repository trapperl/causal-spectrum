from unittest import TestCase
from unittest.mock import patch

import numpy as np

import scope_plans as p


class Planning(TestCase):
    def test_shift_and_signed_regions(self):
        (ordinary, dense), slots = p._transfer(1)
        self.assertEqual(len(set(slots.ravel())), 16)
        self.assertGreater((dense == 2).sum(), (ordinary == 2).sum())
        self.assertGreater((dense == 1).sum(), (ordinary == 1).sum())
        y = np.zeros((2, 64, 64), 'u1')
        for i, j in enumerate(slots[:, 0]):
            a, b = divmod(j, 8)
            y[i, a*8:a*8+8, b*8:b*8+8] = 1
        scores = p._score(y, slots)
        np.testing.assert_equal(scores[:, 0], [64, -64])
        self.assertFalse(scores[:, 1:].any())

    def test_storage_boundaries(self):
        a = np.tile(np.arange(-64, 65), 4)[:p.P*p.G].reshape(p.P, p.G)
        v = p._pack(a, [-a, a])
        np.testing.assert_equal(p._unpack(v), np.stack([a, -a, a]))
        with self.assertRaises(ValueError):
            p._unpack(v + 'AAAA')

    def test_decide_before_truth(self):
        (board, _), goals = p._transfer(13)
        # A stand-in graph writes the last command to every cell.
        rule = (3, np.array([[p.grid.CMD, 0, 1, 0]], dtype='<u2'))
        with patch.object(p.grid, '_reference', side_effect=AssertionError):
            result = p._lock(rule, board, goals)
            for a in result:
                self.assertFalse(a.flags.writeable)
            np.testing.assert_equal(result[0][:, 0, 0], p.control._plans()[:, -1])
            np.testing.assert_equal(result[2], np.zeros(p.G))
            np.testing.assert_equal(result[3], np.zeros(p.G))

    def test_all_domains_locked_before_scoring(self):
        emitted = []
        lock, score = p._lock, p._scored
        def mark(*args):
            emitted.append('predict')
            return lock(*args)
        def reveal(*args):
            emitted.append('score')
            return score(*args)
        with patch.object(p, '_lock', side_effect=mark), patch.object(p, '_scored', side_effect=reveal):
            w = p._case(15400104)
        self.assertEqual(emitted, ['predict']*4 + ['score']*2)
        p._stats([w, w])
        w['dense']['choices'][0][2] ^= 1
        with self.assertRaises(ValueError):
            p._stats([w, w])

    def test_exact_counts_and_unique_ties(self):
        a = np.zeros((p.P, p.G), dtype=int)
        a[1] = 1
        a[2, 0] = 1
        e = dict(scores=p._pack(a, [a, -a]), exact=[64, 0],
                 choices=[[1]*p.G, [0]*p.G, [0]*p.G])
        report = p._summary([e, e])
        self.assertEqual(report['optimal']['first'], 16)
        self.assertEqual(report['unique_optimal']['first'], 14)
        self.assertTrue(report['exact_gain']['supported'])
        self.assertEqual(report['optimal']['constant'], 0)
        self.assertEqual(report['regret']['first'], 0)
        e['exact'][1] = 64
        with self.assertRaises(ValueError):
            p._summary([e, e])
