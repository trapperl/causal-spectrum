"""Validate report timing, scoring keys and coupling across continuations."""
import unittest

import numpy as np

from defer_world import stream
from evidence_world import table
from recovery_train import checkpoint
from sense_memory import readout
from sense_world import targets
from source_bench import data
from source_world import sample


class DeferWorldTests(unittest.TestCase):
    def test_reconstruct_all_original_readings(self):
        d = stream(11)
        factors,reference = data(11)
        np.testing.assert_array_equal(d['factors'],factors)
        np.testing.assert_array_equal(d['reference'],reference)
        np.testing.assert_array_equal(readout(checkpoint(11),reference),targets(factors))
        bank = sample(11,factors,43)
        np.testing.assert_array_equal(d['panel'],bank['panel'])
        n = len(reference)
        for k,length in [('initial',3),('mix',24),('follow',24),('echo',24)]:
            self.assertEqual(d[k].shape,(n,length,3))
            self.assertEqual(d[k].dtype,np.int8)
        changed = (d['echo']!=d['follow']).any(2)
        self.assertFalse(changed[:,:4].any())
        self.assertTrue((changed.sum(1)==9).all())
        self.assertTrue((changed[:,4:].sum(0)>0).all())
        later = d['follow'][changed].reshape(n,9,3)
        device,sensor,bit = np.concatenate([d['initial'],later],axis=1).transpose(2,0,1)
        np.testing.assert_array_equal(device,bank['order'])
        for key,values in [('sensor',sensor),('bits',bit)]:
            np.testing.assert_array_equal(values,np.take_along_axis(bank[key],device,axis=1))

    def test_echo_and_mixed_branches(self):
        d = stream(22,split='fresh',repeats=3,key=75)
        echo = d['echo']
        copies = (echo[:,:,None,:]==d['initial'][:,None,:,:]).all(3).any(2)
        r,t = np.nonzero(~copies)
        self.assertTrue(0.23 < len(r)/copies.size < 0.27)
        device,sensor,bit = echo[r,t].T
        self.assertTrue(np.isin(device,np.arange(12)).all())
        self.assertTrue(np.isin(sensor,[0,1,2]).all())
        physical = d['factors'][r] @ [4,2,1]
        expected = table(22)[physical,sensor]
        np.testing.assert_array_equal(expected,table(22)[7-physical,sensor])
        self.assertTrue(0.12 < (bit!=expected).mean() < 0.17)
        ret = d['returning']
        self.assertEqual(ret.dtype,np.bool_)
        self.assertTrue(0.75 < ret.mean() < 0.85)
        np.testing.assert_array_equal(d['mix'][ret],d['follow'][ret])
        np.testing.assert_array_equal(d['mix'][~ret],echo[~ret])

    def test_coupled_worlds(self):
        ref = stream(33,'train',1,77)
        for mode in ('global','independent','rewired'):
            alt = stream(33,'train',1,77,mode)
            for k in ('panel','reference','returning','factors'):
                np.testing.assert_array_equal(ref[k],alt[k])
            for k in ('initial','echo','follow','mix'):
                np.testing.assert_array_equal(ref[k][:,:,:2],alt[k][:,:,:2])
            self.assertFalse(np.array_equal(ref['initial'],alt['initial']))
        for invalid in (0,False,-1,2.5):
            with self.assertRaises(ValueError):
                stream(11,repeats=invalid)


if __name__=='__main__':
    unittest.main()
