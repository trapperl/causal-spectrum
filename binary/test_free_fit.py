"""Diagnostics for Fourier law discovery, with no scored seeds."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import free_fit as learn
from batch_experiment import Ranker
from free_experiment import SUITE
import pend_discover as lab


BASE = 9147260


def synthetic(z, angle=(2, -1), c=.43):
    q, r, v, w, u = np.moveaxis(z, -1, 0)
    bottom = 1.+c*np.cos(angle[0]*q+angle[1]*r)
    x = .31*u*np.cos(3*r)+1.2*np.sin(q-r)*w*w-.8*v
    y = 3*np.cos(q)*w+.25*v*w*np.sin(2*q+r)-.73*u
    return np.stack((x, y), axis=-1)/bottom[..., None]


class FreeFit(unittest.TestCase):
    def setUp(self):
        self.rng = learn.stream(BASE, 18)

    def test_basis_and_fast_path(self):
        z = self.rng.normal(size=(3, 17, 5))
        x, h = learn.design(z)
        self.assertEqual(x.shape[-1], 87)
        self.assertEqual(h.shape[-1], 12)
        weights = self.rng.normal(size=(learn.SIZE, 2))
        weights[12:65] = 0.
        model = learn.Law(weights, 6, -.5)
        expected = (x@weights)/(1.-.5*h[:, :, 6, None])
        np.testing.assert_allclose(model(z), expected, atol=1.e-12)
        np.testing.assert_allclose(model(-z), -expected, atol=1.e-12)
        np.testing.assert_allclose(model(z[0, 0]), expected[0, 0], atol=1.e-12)
        loaded = learn.Law(**json.loads(json.dumps(model.export(), allow_nan=False)))
        np.testing.assert_array_equal(loaded(z), model(z))
        for coordinate in np.eye(5):
            complex_jac = model(z+1.e-18j*coordinate).imag/1.e-18
            difference = (model(z+1.e-6*coordinate)-model(z-1.e-6*coordinate))/2.e-6
            np.testing.assert_allclose(complex_jac, difference, atol=1.e-7, rtol=1.e-6)
        offset = np.array([0., 0., 0., 0., 3.])
        np.testing.assert_allclose(model(z+offset)+model(z-offset), 2.*expected, atol=1.e-11)

    def test_unfamiliar_synthetic_harmonic(self):
        x = self.rng.uniform(-3., 3., (512, 5))
        y = self.rng.uniform(-3., 3., (128, 5))
        z = self.rng.uniform(-4., 4., (150, 5))
        rank = Ranker()
        with patch.object(lab, 'step', side_effect=AssertionError), \
             patch.object(learn, '_reference', side_effect=AssertionError):
            a, = learn.fit((x, synthetic(x)), (y, synthetic(y)), rank)
            np.testing.assert_array_equal(learn.FREQ[a.index], [2, -1])
            np.testing.assert_allclose(a(z), synthetic(z), atol=1.e-7)
            self.assertEqual(rank.count, 18)
            dumped = a.export()
            b = learn.refit(a, (y, synthetic(y, c=-.33)))
            self.assertEqual(dumped, a.export())
            self.assertEqual(a.index, b.index)
            np.testing.assert_array_equal(a.weights != 0., b.weights != 0.)
            np.testing.assert_allclose(b(z), synthetic(z, c=-.33), atol=1.e-7)

    def test_evaluation_isolation_and_row_invariance(self):
        z = self.rng.uniform(-3., 3., (2, 640, 5))
        y = np.stack([synthetic(z[0]), synthetic(z[1], angle=(0, 3))])
        train, valid = (z[:, :512], y[:, :512]), (z[:, 512:], y[:, 512:])
        old = z.copy()
        a, b = learn.fit(train, valid)
        rev = learn.fit(tuple(x[::-1] for x in train), tuple(x[::-1] for x in valid))
        np.testing.assert_array_equal(z, old)
        self.assertEqual(a.export(), rev[1].export())
        self.assertEqual(b.export(), rev[0].export())
        np.testing.assert_array_equal(learn.FREQ[b.index], [0, 3])
        y[1] *= -1.
        self.assertEqual(learn.fit(train, valid)[0].export(), a.export())

    def test_reference_off_grid(self):
        z = self.rng.uniform(-1., 1., (100, 5))*[np.pi, np.pi, 15., 15., 5.]
        for p, lengths in [([.05, .21, .1], [.4, .3]),
                           ([.85, .13, .04], [.29, .22]),
                           ([.73, .4, .16], [.51, .36])]:
            p, lengths = np.array(p), np.array(lengths)
            law = learn._reference(p, lengths)
            nxt = lab.step(p, lengths, z[:, :4], z[:, 4])
            np.testing.assert_allclose(law(z), (nxt[:, 2:]-z[:, 2:4])/lab.DT,
                                       rtol=1.e-9, atol=1.e-7)
            self.assertLess(np.count_nonzero(law.weights), law.weights.size/2)

    def test_bad_shapes_and_singularity(self):
        z = self.rng.normal(size=(512, 5))
        y = synthetic(z)
        with self.assertRaises(ValueError):
            learn.fit((z[:, :-1], y), (z, y))
        with self.assertRaises(ValueError):
            learn.fit((z, y), (z, y[:-1]))
        with self.assertRaises(ValueError):
            learn.fit((z[:30], y[:30]), (z, y))
        with self.assertRaises(ValueError):
            learn.Law(np.zeros((learn.SIZE, 2)), 1, 1.)
        with self.assertRaises(ValueError):
            learn.Law(np.zeros((learn.SIZE, 2)), -1, .2)
        with self.assertRaises(ValueError):
            learn.refit(None, (z[None].repeat(2, axis=0), y[None].repeat(2, axis=0)))

    def test_costs_and_data_split(self):
        trace = {}
        row = SUITE.block('056', BASE, 16, trace=trace)
        self.assertEqual(row['comparisons'], 16*(625+36))
        self.assertEqual(len(trace['learned']), 16)
        self.assertEqual(trace['learned'][0], row['model']['selected'])
        self.assertLess(len(json.dumps(row['model'], allow_nan=False)), 32768)
        np.testing.assert_allclose(trace['lengths'][:8], np.tile(lab.LENGTHS, (8, 1)))
        self.assertTrue((np.array(trace['lengths'][8:12]) < lab.LENGTHS).all())
        self.assertTrue((np.array(trace['lengths'][12:]) > lab.LENGTHS).all())
        for key, size in zip(SUITE.columns('056'), row['sizes']):
            group = key.split('/')[0]
            n = 192 if group.startswith('rollout') else 8 if group in ('standard', 'shifted') else 16
            self.assertEqual(size, n)


if __name__ == '__main__':
    unittest.main()
