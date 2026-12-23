"""Check physical gate choices, interventions and noise without a learned model."""
from itertools import product
import unittest

import numpy as np

from evidence_world import table
from source_world import groups, sample


STATES = np.array(list(product((0,1),repeat=3)),np.uint8)


class SourceWorldTests(unittest.TestCase):
    def test_panels_and_complement_symmetry(self):
        f = np.tile(STATES,(16,1))
        for seed in (11,22,33,44,55):
            base = sample(seed,f,3)
            twin = sample(seed,1-f,3)
            self.assertEqual(set(base),{'panel','sensor','bits','order'})
            self.assertEqual(base['panel'].dtype,np.int8)
            self.assertEqual(base['sensor'].dtype,np.uint8)
            self.assertEqual(base['bits'].dtype,np.uint8)
            values = table(seed)[f @ [4,2,1]]
            np.testing.assert_array_equal(base['panel'][:,:3],values[:,:3])
            self.assertTrue((base['panel'][:,3:]==-1).all())
            for name in ('panel','sensor','order'):
                np.testing.assert_array_equal(base[name],twin[name])
            np.testing.assert_array_equal(base['bits'],1-twin['bits'])
            order = base['order']
            self.assertEqual(order.shape,(len(f),12))
            self.assertTrue((np.sort(order,axis=1)==np.arange(12)).all())
            self.assertGreater(len(np.unique(order,axis=0)),1)
            self.assertFalse(np.array_equal(order,sample(seed,f,4)['order']))

    def test_paired_intervention(self):
        profiles = set()
        for seed in (11,22,33,44,55):
            ids = groups(seed)
            profiles.add(tuple(np.bincount(ids)))
            rewired = groups(seed,True)
            self.assertEqual(sorted(ids),sorted(rewired))
            self.assertNotEqual(ids,rewired)
            for mode,wiring in [('shared',ids), ('rewired',rewired),
                                ('global',[0]*12), ('independent',list(range(12)))]:
                base = sample(seed,STATES,17,mode)
                for source in set(wiring):
                    changed = sample(seed,STATES,17,mode,flip_group=source)
                    for name in ('panel','sensor','order'):
                        np.testing.assert_array_equal(base[name],changed[name])
                    affected = np.array(wiring)==source
                    self.assertTrue(((base['bits']^changed['bits'])==affected).all())
        self.assertEqual(profiles,{(4,3,2,2,1),(5,3,2,1,1),(3,3,3,2,1)})

    def test_same_accuracy_different_disagreement(self):
        # 12% upstream XOR 3% local. For two devices on the same source
        # the upstream flip cancels exactly when comparing residuals.
        f = np.tile(STATES,(2048,1))
        p = .12*.97 + .88*.03
        readings = table(22)[f @ [4,2,1]]
        initial = sample(22,f,8)
        for mode,wiring in [('shared',groups(22)), ('rewired',groups(22,True)),
                            ('independent',list(range(12))),('global',[0]*12)]:
            trial = sample(22,f,8,mode)
            for name in ('panel','sensor','order'):
                np.testing.assert_array_equal(initial[name],trial[name])
            correct = np.take_along_axis(readings,trial['sensor'],axis=1)
            errors = correct^trial['bits']
            np.testing.assert_allclose(errors.mean(0),p,atol=.015)
            a,b = np.triu_indices(12,1)
            disagreement = (errors[:,a]^errors[:,b]).mean(0)
            ids = np.asarray(wiring)
            target = np.where(ids[a]==ids[b],2*.03*.97,2*p*(1-p))
            np.testing.assert_allclose(disagreement,target,atol=.02)

    def test_bad_input(self):
        for split in (-1,1.5,False):
            with self.assertRaises(ValueError):
                sample(11,STATES,split)
        for invalid in ({'mode':'missing'}, {'flip_group':-1}, {'flip_group':5}):
            with self.assertRaises(ValueError):
                sample(11,STATES,2,**invalid)
        with self.assertRaises(ValueError):
            sample(11,[[1,0,2]],1)


if __name__=='__main__':
    unittest.main()
