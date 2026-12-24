import unittest
from unittest.mock import patch

import numpy as np

import scope_probes as p


class Probes(unittest.TestCase):
    def test_equal_budget_and_coverage(self):
        for shuffled in (False,True):
            x = p.probes(22,shuffled)
            self.assertEqual(x.shape,(6,48,48))
            self.assertTrue((x.sum((1,2))==384).all())
            self.assertTrue((x.sum(0)==1).all())

    def test_disjoint_reachable_cells(self):
        x = p.probes(12)
        incoming = sum(np.roll(x,(1,j),axis=(1,2)) for j in (-1,0,1))
        self.assertEqual(incoming.max(),1)
        self.assertFalse((x&incoming).any())

    def test_arbitrary_unstructured_maps(self):
        s = np.random.default_rng(14)
        layout = s.integers(3,size=(48,48),dtype='u1')
        links = p._observe(layout,[p.probes(111)]*2)
        np.testing.assert_equal(links,np.stack([2-layout,layout]))

    def test_transfer_without_fit_or_simulator(self):
        graph = p._learn(15400110)
        fields = p.patches
        with patch.object(fields,'_fit',side_effect=AssertionError):
            a = p._trial(11,graph)
            self.assertEqual(a['mistakes'][0],0)
        with patch.object(fields,'_true',side_effect=AssertionError):
            states = fields._forecast(graph,np.zeros((2,48,48),'u1'),
                                      fields._scenes(1,2,1)[0],np.arange(32)%2)
            self.assertFalse(states.flags.writeable)

    def test_changed_score_rejected(self):
        row = p.run(15400110,True)
        p.verify(row)
        row['scores']['spaced']['terminal'] = -1.
        with self.assertRaises(ValueError):
            p.verify(row)
