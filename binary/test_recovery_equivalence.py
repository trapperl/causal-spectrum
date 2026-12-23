"""Check the equivalence classes, sparse reference and causal timing."""
import unittest

import numpy as np

from logic_rules import load
from recovery_model import calibrate, representatives, run
from recovery_train import checkpoint, inputs
from recovery_world import make_stream
from pathlib import Path


class EquivalenceTests(unittest.TestCase):
    def test_minimum_distance_and_irreducible_tie(self):
        table = np.array([[int(i & k).bit_count()%2 for i in range(8)] for k in (3,5,6)])
        choice = representatives(table)
        for ref in range(8):
            for state in range(8):
                member = int(choice[ref,state])
                np.testing.assert_array_equal(table[:,member],table[:,state])
                self.assertLessEqual((ref ^ member).bit_count(),1)
        # 01 and 10 are indistinguishable and both one edit away from 00.
        self.assertEqual(representatives([[0,1,1,0]])[0,2],2)

    def test_clean_calibration_and_blind_reference(self):
        data = make_stream(11,'fresh')
        model = checkpoint(11)
        published = Path(__file__).with_name('recovery-results')
        p = load(published/'11.json')
        self.assertEqual(calibrate(model,p['tables'],*inputs(data)),p)
        values = inputs(data,'damaged')
        policy = dict(p,nearest=True)
        trace,alarms,_ = run(model,policy,*values)
        prefix = [values[0]]+[v[:,:29] for v in values[1:]]
        prefix_trace,prefix_alarms,_ = run(model,policy,*prefix)
        np.testing.assert_array_equal(trace[:,:29],prefix_trace)
        np.testing.assert_array_equal(alarms[:,:29],prefix_alarms)
        # The reference has no access to the physically correct taps.
        ignore = dict(policy,tables=[[-1]*8 for _ in range(5)])
        off,requests,_ = run(model,ignore,*values)
        clean,_,_ = run(model,ignore,*inputs(data))
        np.testing.assert_array_equal((off != clean).any(2),
                                      np.arange(off.shape[1]) >= data['when'][:,None])
        self.assertTrue((requests==-1).all())


if __name__ == '__main__':
    unittest.main()
