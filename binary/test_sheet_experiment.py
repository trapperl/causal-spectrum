"""Checks for the trial design and what is allowed to transfer in 005."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from sheet_experiment import (accumulate, audit, blank, block, fingerprint, paired,
                              play, probe_api, summarize)
from sheet_learner import empty, practice
from sheet_search import search
from sheet_world import ROWS, execute, make


class StudyTests(unittest.TestCase):
    def test_audit_requires_all_inputs(self):
        w = make(710010, 2)
        f = w['programs'][:, 0]
        y = execute(w['wiring'], f)
        demo = np.tile(np.arange(16), (2, 1))
        choice = dict(program=f, paid=np.array([0, 24]), ties=np.ones(2), searches=np.ones(2))
        result = audit(w['wiring'], y, demo, choice)
        self.assertEqual((result['solved'], result['quick'], result['free']), (2,2,1))
        y[0, 63] ^= 1
        y[1, 11] ^= 1
        result = audit(w['wiring'], y, demo, choice)
        self.assertEqual((result['solved'], result['overfit'], result['example_failures'],
                          result['heldout_errors']), (0,1,1,1))

    def test_limited_practice_is_independent_of_diagnostic_rollout(self):
        w = make(710011, 2)
        rng = np.random.default_rng(73404)
        for directed in (True, False):
            memory = empty(2)
            for step in range(7):
                ix = w['demos'][:, step]
                x = ROWS[ix]
                y = np.take_along_axis(w['targets'][:, step], ix, axis=1)
                order = rng.permuted(np.tile(np.arange(96), (2,1)), axis=1)
                saved = memory.copy()
                ask, _ = probe_api(w['wiring'])
                _, disposable = play(memory, x, y, order, ask, search, 'practice')
                disposable[:] = 4
                np.testing.assert_array_equal(memory, saved)
                ask, log = probe_api(w['wiring'])
                memory = practice(memory, x, y, order, ask, search, directed)
                self.assertEqual(len(log), 1)
                i, b, l, r, v = log[0].T
                self.assertTrue((saved[i,b,l,r] == 4).all())
                saved[i,b,l,r] = v
                np.testing.assert_array_equal(memory, saved)
                np.testing.assert_array_equal((memory != 4).sum((1,2,3)), 12*(step+1))

    def test_reference_and_paired_totals(self):
        path = Path(__file__).parent/'sheet-results'/'cpu.json'
        reference = json.loads(path.read_text())
        record, _ = block(749800, 4, None, True)
        self.assertEqual(record['comparisons'], reference['comparisons'])
        self.assertEqual(fingerprint(record), reference['digest'])
        progress = blank()
        self.assertEqual(summarize(progress)['completed'], 0)
        accumulate(progress, record)
        self.assertIsNone(summarize(progress)['paired']['later/practice-fresh']['edits']['se'])
        accumulate(progress, record)
        s = summarize(progress)
        self.assertEqual(s['totals']['later']['fresh']['n'], 56)
        for name, row in s['totals']['later'].items():
            self.assertEqual(row['n'], row['solved']+row['overfit']+row['example_failures'])
            self.assertEqual(row['edits'], sum(s['totals'][f'goal_{i}'][name]['edits']
                                                for i in range(2,9)))
        diff = s['paired']['later/practice-fresh']['edits']
        self.assertEqual(diff['se'], 0)
        self.assertAlmostEqual(diff['gain'], (s['totals']['later']['fresh']['edits'] -
                                               s['totals']['later']['practice']['edits'])/56)
        # Two blocks, 10 goals apiece, net edit savings of 3 and 7.
        v = paired(dict(total=10, squares=58, n=20, wins=2, ties=0, blocks=2))
        self.assertEqual((v['gain'],v['se']), (.5,.2))

    def test_changing_hidden_outputs_cannot_change_learning(self):
        w = make(710012, 1)
        with patch('sheet_experiment.make', return_value=w):
            first = block(710012, 1)[0]
            # Keep all observations and all demonstration values identical.
            for y, visible in zip(w['targets'][0], w['demos'][0]):
                hidden = np.ones(64, dtype=bool)
                hidden[visible] = False
                y[hidden] ^= 1
            w['programs'] = None
            second = block(710012, 1)[0]
        self.assertEqual(first['trace'], second['trace'])
        self.assertNotEqual(first['totals'], second['totals'])


if __name__ == '__main__':
    unittest.main()
