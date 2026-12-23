"""Controls for withholding checks, information flow and paired scoring in 007."""
import json
from pathlib import Path
import unittest

import numpy as np

from bound_experiment import audit
from bound_policy import DEFER, fit
from trust_experiment import METHODS, accumulate, blank, block, fingerprint, panel, summarize
from trust_policy import apply, histories, learn_checked, train
from trust_world import make


class TrustPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        w = make(898001, 2, 'test')
        cls.public = {k:v for k,v in w.items() if k != 'truth'}
        cls.public['check_order'] = np.tile(np.arange(64), (20,1))
        cls.views = histories(cls.public)

    def test_inaccessible_values_never_used(self):
        a = self.public['observed'].copy()
        a[~self.public['available']] ^= 1
        revised = histories(dict(self.public, observed=a))
        for h, other in zip(self.views, revised):
            for k in h:
                np.testing.assert_array_equal(h[k], other[k])

    def test_late_check_changes_evidence_but_cannot_refit_or_change_past(self):
        _, fixed, frozen = self.views
        last = frozen['picks'][:,-1]
        a = self.public['observed'].copy()
        from bound_bank import library
        table = library()[0]
        prediction = table[frozen['stats'][:,4,0,0],last]
        # Give the first finalist all passes, then change only its final check.
        ix = np.arange(len(a))
        for q in fixed['picks'][:,4:].T:
            a[ix,q] = table[frozen['stats'][:,4,0,0],q]
        clean = histories(dict(self.public, observed=a))[2]
        a[ix,last] = prediction ^ 1
        changed = histories(dict(self.public, observed=a))[2]
        np.testing.assert_array_equal(clean['states'][:,:8],changed['states'][:,:8])
        np.testing.assert_array_equal(clean['stats'],changed['stats'])
        np.testing.assert_array_equal(clean['picks'],fixed['picks'])
        self.assertTrue(np.all(clean['states'][:,-1] != changed['states'][:,-1]))
        for step in range(5,9):
            np.testing.assert_array_equal(changed['stats'][:,step],fixed['stats'][:,4])

    def test_unobserved_parent_defers_and_sparse_bin_pools(self):
        states = np.zeros((16,9),np.int64)
        states[0,:] = 1
        errors = np.ones((16,9,2),bool)
        errors[1:,:,0] = False
        policy = learn_checked(states,errors,np.ones(16,np.int64))
        self.assertEqual(policy[8,1],0)
        self.assertEqual(policy[8,9],0)
        self.assertTrue((policy[:,27:] == DEFER).all())

    def test_original_is_006_and_deployment_needs_no_labels(self):
        views, truth, _, _ = panel(898002,2,'train')
        models = train(views,truth,2)
        original = fit(views[0]['states'][:14], audit(views[0],truth)[:14])[0]
        np.testing.assert_array_equal(original,models['original'])
        for _, (action,stop) in apply(models,self.views).values():
            self.assertTrue(((stop>=0) & (stop<=8)).all())
            self.assertTrue(((action>=0) & (action<=DEFER)).all())

    def test_reference_and_totals(self):
        ref = json.loads((Path(__file__).parent/'trust-results'/'cpu.json').read_text())
        r, _ = block(899800,4)
        self.assertEqual(r['comparisons'],19936)
        self.assertEqual(fingerprint(r),ref['digest'])
        self.assertEqual(r['selected'],min(r['dev_loss'],key=r['dev_loss'].get))
        for method in METHODS:
            x = r['totals']['all'][method]
            self.assertEqual(x['n'],40)
            self.assertEqual(x['correct']+x['wrong']+x['defer'],40)
            self.assertEqual(x['loss'],100*x['wrong']+30*x['defer']+x['queries'])
            self.assertEqual(r['totals']['novel'][method]['correct'],0)
            self.assertEqual(r['totals']['exception'][method]['correct'],0)
            twin = r['totals']['twins'][method]
            self.assertLessEqual(twin['correct'],twin['wrong'])
        progress = blank()
        for i in range(128):
            accumulate(progress,r)
        result = summarize(progress)
        self.assertLess(len(json.dumps(result,indent=2)), 900000)
        x = result['paired']['all/checked-original']['loss']
        self.assertEqual(x['se'],0)
        arms = r['totals']['all']
        self.assertEqual(x['gain'],(arms['original']['loss']-arms['checked']['loss'])/40)


if __name__ == '__main__':
    unittest.main()
