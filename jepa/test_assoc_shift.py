"""Checks for location search, first-closure semantics and stable candidate keys."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from .assoc_experiment import journal
from .assoc_shift import axes, shifted_scores, shifts
from .assoc_world import layouts
from .memory_store import Memory
from .world import split_layouts


class AssociationTransferTests(unittest.TestCase):
    def test_translation_orbit(self):
        b=np.zeros((256,2))
        b[1,0]=b[18,1]=1.
        moments=np.ones(14,dtype=complex)
        variants=list(shifts(b))
        self.assertEqual(len(variants),4)
        for i,test in enumerate(variants):
            original,shifted,invariant=shifted_scores(
                b[None],moments[None],test,moments,8)
            self.assertAlmostEqual(original[0],float(i==0))
            self.assertAlmostEqual(shifted[0],1.)
            self.assertAlmostEqual(invariant[0],1.)

    def test_projected_columns_are_orthonormal(self):
        rng=np.random.default_rng(53)
        b=axes(rng.normal(size=(32,10)),rng.normal(size=(4,10,2)))
        for v in b:
            np.testing.assert_allclose(v.T@v,np.eye(2),atol=1.e-10)
        np.testing.assert_array_equal(axes(np.zeros((32,10)),rng.normal(size=(1,10,2))),0.)

    def test_disjoint_layouts(self):
        pool=set(map(tuple,layouts()))
        self.assertEqual(len(pool),256)
        for x in split_layouts().values():
            self.assertTrue(pool.isdisjoint(map(tuple,x)))

    def test_no_overwrite_or_transfer_leak(self):
        def event(kind,count,index):
            return dict(kind=kind,seed=11,index=index,target='old',truth=count,
                        result=dict(count=count,strength=.9,rankings={'phase':('old',.8)}))
        events=[event('moved',5,0),event('return',8,1),event('conflict',4,2)]
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/'copy.sqlite'
            records=[dict(id='old',a=[],b=[])]
            report=journal(events,.5,db,records)
            self.assertEqual(report['correct'],1)
            self.assertEqual(report['already_closed'],1)
            self.assertEqual(report['inputs'],2)
            with Memory(db) as saved:
                self.assertEqual(saved.db.execute('SELECT decision FROM items').fetchone(),(8,))
            with self.assertRaises(FileExistsError):
                journal(events,.5,db,records)


if __name__=='__main__':
    unittest.main()
