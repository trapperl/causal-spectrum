import unittest
from unittest.mock import patch

import numpy as np

import bound_search
from bound_bank import library
from bound_world import make
from row_search import trace


def panel():
    world = make(998501, 2)
    return {k: world[k] for k in ('available', 'demos', 'observed', 'order')}


class ReadLog:
    """Record actual input access, including any accidental rereads during replay."""
    def __init__(self, rows):
        self.rows = rows
        self.shape = rows.shape
        self.keys = []

    def __getitem__(self, key):
        self.keys.append(key[1].copy())
        return self.rows[key]


class RowSearchTests(unittest.TestCase):
    def test_first_winner_and_inclusive_neighbor_votes(self):
        # Candidates 0, 1, 2 tie on demos. The first predicts a minority
        # value at row 48. Candidate 3 trails by one, candidate 4 by two.
        table = np.zeros((5, 64), np.uint8)
        table[1:3, 48] = 1
        table[1, 20] = 1
        table[2, 21] = 2
        table[3, 0] = 1
        table[4, :2] = 1
        public = dict(demos=np.arange(16)[None, :], order=np.arange(64)[None, :],
                      available=np.arange(64)[None, :] < 48,
                      observed=np.zeros((1, 64), np.uint8))
        with patch('row_search.library', return_value=(table, 1)):
            h = trace(public)
        self.assertEqual(h['winner'][0, 0], 0)
        self.assertEqual(h['count'][0, 0], 3)
        self.assertEqual(h['near_count'][0, 0], 4)
        self.assertEqual(h['pred'][0, 0, 0], 0)
        self.assertEqual(h['votes'][0, 0, 0], 1)
        self.assertEqual(h['near_votes'][0, 0, 0], 2)
        np.testing.assert_array_equal(h['split'][0], [1, 1, 0, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(h['picks'][0], [21, 20, 47, 46, 45, 44, 43, 42])

    def test_directed_search_matches_006(self):
        p = panel()
        ix = np.arange(len(p['demos']))
        val = p['observed']
        table, old = library()
        stats, picks, split = bound_search.trace(
            table, old, p['demos'], val[ix[:, None], p['demos']], p['available'], p['order'],
            lambda step, key: val[ix, key], return_split=True)
        h = trace(p)
        self.assertEqual(sum(a.size for a in h.values()), len(ix)*501)
        self.assertTrue(all(a.dtype == np.int64 for a in h.values()))
        np.testing.assert_array_equal(h['picks'], picks)
        np.testing.assert_array_equal(h['split'], split)
        best = stats[..., 1].min(axis=2)
        first = np.where(stats[:, :, 0, 1] == best, stats[:, :, 0, 0], stats[:, :, 1, 0])
        np.testing.assert_array_equal(h['winner'], first)
        np.testing.assert_array_equal(h['best'], best)
        tied = (stats[..., 1] == best[:, :, None])*stats[..., 2]
        np.testing.assert_array_equal(h['count'], tied.sum(axis=2))
        for k, a in h.items():
            np.testing.assert_array_equal(a[-4:-2], a[-2:], err_msg=k)

    def test_support_at_nonzero_error(self):
        p = panel()
        h = trace(p)
        table = library()[0]
        i, t = np.unravel_index(h['best'].argmax(), h['best'].shape)
        self.assertGreater(h['best'][i, t], 0)
        evidence = np.r_[p['demos'][i], h['picks'][i, :t]]
        errors = (table[:, evidence] != p['observed'][i, evidence]).sum(axis=1)
        hidden = np.flatnonzero(~p['available'][i])
        pred = table[errors.argmin(), hidden]
        np.testing.assert_array_equal(h['hidden'][i], hidden)
        np.testing.assert_array_equal(h['pred'][i, t], pred)
        for name, gap in (('', 0), ('near_', 1)):
            members = table[errors <= errors.min()+gap]
            self.assertEqual(h[name+'count'][i, t], len(members))
            np.testing.assert_array_equal(h[name+'votes'][i, t],
                                          (members[:, hidden] == pred).sum(axis=0))

    def check_reads(self, torch=None):
        p = panel()
        saved = {k: x.copy() for k, x in p.items()}
        log = ReadLog(p['observed'])
        result = trace(dict(p, observed=log), torch=torch, verify=True)
        self.assertEqual(len(log.keys), 9)
        np.testing.assert_array_equal(log.keys[0], p['demos'])
        np.testing.assert_array_equal(np.column_stack(log.keys[1:]), result['picks'])
        seen = np.column_stack(log.keys)
        self.assertTrue(np.take_along_axis(p['available'], seen, 1).all())
        self.assertTrue((np.diff(np.sort(seen, axis=1), axis=1) > 0).all())
        for k, value in p.items():
            np.testing.assert_array_equal(value, saved[k])

    def test_only_demos_and_paid_answers(self):
        self.check_reads()

    def test_hidden_and_future_values_cannot_change_prefix(self):
        p = panel()
        before = trace(p)
        val = p['observed']
        val[~p['available']] = 255
        for k, a in trace(p).items():
            np.testing.assert_array_equal(a, before[k])
        ix = np.arange(len(val))[:, None]
        allowed = p['available'].copy()
        allowed[ix, p['demos']] = False
        allowed[ix, before['picks'][:, :3]] = False
        val[allowed] = (val[allowed]+1) % 4
        for k, a in trace(p).items():
            # Before buying answer four, the fourth question is already chosen.
            np.testing.assert_array_equal(a[:, :4], before[k][:, :4], err_msg=k)

    def test_malformed_panel_and_guard(self):
        p = panel()
        with self.assertRaises(ValueError):
            trace(dict(p, available=np.ones_like(p['available'])))
        p['demos'][0, 0] = np.flatnonzero(~p['available'][0])[0]
        with self.assertRaises(ValueError):
            trace(p)
        with self.assertRaises(TimeoutError):
            trace(panel(), guard=unittest.mock.Mock(side_effect=[None, TimeoutError()]))

    def test_cuda_full_replay(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch absent')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        with patch('row_search.CHUNK', 5):
            self.check_reads(torch)


if __name__ == '__main__':
    unittest.main()
