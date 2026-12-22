"""Check ID-free angular comparisons under changes of rows and coordinate axes."""
import unittest
import numpy as np

from .assoc_features import ORDERS, compare, sketch


def ring(k, copies=8, phase=0.):
    theta = phase + np.arange(k*copies)*(2*np.pi/k)
    return np.column_stack([np.cos(theta), np.sin(theta)])


def direct_moments(x):
    theta = np.arctan2(x[:, 1], x[:, 0])
    return np.exp(1j*theta[:, None]*ORDERS).mean(axis=0)


class AssocFeaturesTests(unittest.TestCase):
    def test_right_singular_vectors_and_unscaled_angles(self):
        rng = np.random.default_rng(41)
        for n,d in ((17,36),(54,13)):
            with self.subTest(n=n,d=d):
                x = rng.normal(size=(n,d))
                x[:,0] *= 3.7
                x[:,1] *= 1.8
                basis,moments,center = sketch(x)
                self.assertEqual(basis.shape,(d,2))
                self.assertEqual(moments.dtype,np.complex128)
                self.assertEqual(moments.shape,(14,))
                np.testing.assert_allclose(center, x.mean(axis=0))
                _,_,vt = np.linalg.svd(x - center,full_matrices=False)
                np.testing.assert_allclose(basis.T@basis,np.eye(2),atol=1.e-12)
                np.testing.assert_allclose(basis@basis.T,vt[:2].T@vt[:2],atol=1.e-12)
                projected = (x-center)@basis
                np.testing.assert_allclose(moments,direct_moments(projected),atol=1.e-12)

    def test_shuffled_and_translated_panels(self):
        rng = np.random.default_rng(47)
        x = ring(7,copies=5)@rng.normal(size=(2,63))
        x += rng.normal(scale=.03,size=x.shape)
        first = sketch(x)
        offset = rng.normal(size=63)
        second = sketch(rng.permutation(x)+offset)
        overlap,agreement = compare(*first[:2],*second[:2])
        self.assertAlmostEqual(overlap,1.)
        np.testing.assert_allclose(second[2]-first[2],offset,atol=1.e-12)
        np.testing.assert_allclose(agreement,np.abs(first[1])**2,atol=1.e-11)

    def test_independent_signs_rotations_and_reflections(self):
        x = np.random.default_rng(17).normal(size=(81,2)) + [.8,-.1]
        original = direct_moments(x)
        t = .382
        q = np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])
        for signs in ((1,1),(-1,1),(1,-1),(-1,-1)):
            for base in (np.eye(2),q):
                transform = base@np.diag(signs)
                new = direct_moments(x@transform)
                overlap,agreement = compare(np.eye(2),original,transform,new)
                self.assertAlmostEqual(overlap,1.)
                np.testing.assert_allclose(agreement,abs(original)**2,atol=1.e-12)
                _,reverse = compare(transform,new,np.eye(2),original)
                np.testing.assert_allclose(reverse,agreement,atol=1.e-12)

    def test_same_plane_different_counts_and_independent_rows(self):
        a = sketch(ring(8,copies=11,phase=.13))
        for count, expected in ((8,1.),(5,0.)):
            b = sketch(ring(count,copies=7,phase=.13))
            overlap,agreement = compare(*a[:2],*b[:2])
            self.assertAlmostEqual(overlap,1.)
            self.assertAlmostEqual(agreement[8-3],expected)

    def test_true_phase_shift_survives_alignment(self):
        old = sketch(ring(8))
        shifted = sketch(ring(8,phase=np.pi/8))
        overlap,agreement = compare(*old[:2],*shifted[:2])
        self.assertAlmostEqual(overlap,1.)
        self.assertAlmostEqual(agreement[8-3],-1.)
        self.assertAlmostEqual(agreement[16-3],1.)

    def test_orthogonal_and_partly_shared_planes(self):
        old = np.eye(4)[:,:2]
        m = direct_moments(ring(5))
        for first,expected in ((2,0.),(1,.5)):
            new = np.eye(4)[:,first:first+2]
            overlap,agreement = compare(old,m,new,m)
            self.assertAlmostEqual(overlap,expected)
            np.testing.assert_array_equal(agreement,np.zeros(14))

    def test_zero_keys_and_invalid_features(self):
        for x in (np.zeros((6,4)),np.arange(24).reshape(6,4),np.ones((2,3))):
            basis,moments,_ = sketch(x)
            self.assertEqual(basis.shape,(x.shape[1],2))
            self.assertFalse(basis.any())
            self.assertFalse(moments.any())
        for x in (np.zeros((0,2)),np.zeros(5),np.array([[np.nan,2.]])):
            with self.assertRaises(ValueError):
                sketch(x)


if __name__=='__main__':
    unittest.main()
