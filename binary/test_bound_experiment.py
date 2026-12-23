"""Integration checks for 006 replay, pooling and hidden information."""
import json
from pathlib import Path
import unittest

import numpy as np

from bound_experiment import (accumulate, audit, blank, block, evaluate, fingerprint,
                              observe, paired, panel, summarize)
from bound_world import make


class StudyTests(unittest.TestCase):
    def test_unseen_operation_is_reserved(self):
        raw = make(771010, 3)
        practice = panel(771010, 3)
        test = panel(771010, 3, True)
        for name,x in raw.items():
            np.testing.assert_array_equal(test[name], x)
            np.testing.assert_array_equal(practice[name], np.delete(x, np.s_[15:18], 0))

    def test_invisible_changes_do_not_change_questions(self):
        w = panel(771012, 3, True)
        h = observe(w, True)
        before = audit(h, w['truth'])
        w['truth'] ^= 1
        w['observed'][~w['available']] ^= 1
        after = observe(w, True)
        for k in h:
            np.testing.assert_array_equal(h[k], after[k])
        self.assertFalse(np.array_equal(before,audit(after,w['truth'])))
        for k in ('stats','states','picks','split'):
            np.testing.assert_array_equal(h[k][-6:-3],h[k][-3:])
        after['picks'][-1,0] ^= 1
        with self.assertRaisesRegex(AssertionError,'Twin'):
            evaluate(3, {'active':after}, {}, w['truth'])

    def test_deterministic_reference_and_counts(self):
        ref = json.loads((Path(__file__).parent/'bound-results'/'cpu.json').read_text())
        r,_ = block(799800,4,None,True)
        self.assertEqual(fingerprint(r),ref['digest'])
        self.assertEqual(r['comparisons'],ref['comparisons'])
        self.assertEqual(r['comparisons'],89*4*(7*3+8*2))
        p = blank()
        self.assertEqual(summarize(p)['completed'],0)
        accumulate(p,r)
        self.assertIsNone(summarize(p)['paired']['all/vs_fixed']['loss']['se'])
        accumulate(p,r)
        s = summarize(p)
        for m, counts in s['totals']['all'].items():
            self.assertEqual(counts['n'],64)
            self.assertEqual(counts['answered'],counts['correct']+counts['wrong'])
            self.assertEqual(counts['answered'],counts['old']+counts['extended'])
            self.assertEqual(counts['loss'],100*counts['wrong']+30*counts['defer']+counts['queries'])
            self.assertEqual(s['totals']['outside'][m]['correct'],0)
            for key,v in counts.items():
                self.assertEqual(v,sum(s['totals'][g][m][key]
                                       for g in ('outside','twins','feasible')))
        diff = s['paired']['all/vs_fixed']['loss']
        self.assertEqual(diff['se'],0)
        self.assertAlmostEqual(diff['gain'],s['rates']['all']['fixed']['mean_loss'] -
                               s['rates']['all']['learned']['mean_loss'],places=5)
        # Net savings 3 and 7 over two equal blocks, 10 episodes each.
        sample = paired(dict(blocks=2,n=20,gain=10,squares=58,wins=2,ties=0))
        self.assertEqual((sample['gain'],sample['se']),(.5,.2))


if __name__ == '__main__':
    unittest.main()
