import json
from pathlib import Path
import unittest

import numpy as np
import bitmotion as b


class Tests(unittest.TestCase):
    def test_signatures_and_fallback(self):
        x = np.tile(np.eye(4, dtype=bool)[None,...,None], (3,1,1,1))
        active, bank, n = b.learn(x, np.roll(x, 1, axis=2))
        self.assertEqual(n,1)
        self.assertEqual(len(bank),4)
        np.testing.assert_array_equal(active, np.arange(4))
        # Duplicated input signatures give no unique permutation.
        x[:,:,1] = x[:,:,0]
        self.assertEqual(b.learn(x,x)[2],0)

    def test_score(self):
        rng = np.random.default_rng(40)
        for bits in (1,2):
            active = np.arange(19)
            bank = np.array([rng.permutation(19) for _ in range(8)])
            x, y = [b.sensor(rng.normal(size=(50,19)), bits) for _ in range(2)]
            packed = b.evidence(x, y, active, bank)
            v, w = [q[...,0].astype(np.int32)-(q[...,1] if bits==2 else 0) for q in (x,y)]
            direct = (2000 * (v[:,bank] * w[:,None]).sum(-1)) // np.maximum(
                1, (abs(v[:,bank]) + abs(w[:,None])).sum(-1))
            np.testing.assert_array_equal(direct, packed)
            self.assertEqual(packed.dtype.kind, 'i')

    def test_prediction_precedes_outcome(self):
        x = np.zeros((12,3,2), np.int32)
        x[:,:,0] = 1000
        y = x.copy()
        y[6:] = [0,1000]
        a, c = [b.choose(b.prior_states(z,6)) for z in (x,y)]
        np.testing.assert_array_equal(a[0], c[0])
        np.testing.assert_array_equal(c[:3,0], [0,-1,1])

    def test_replay(self):
        archived = json.loads(Path(__file__).with_name('results.json').read_text())
        self.assertEqual(json.loads(json.dumps(b.run())), archived)


if __name__ == '__main__':
    unittest.main()
