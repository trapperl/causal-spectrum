"""060. Test scaling with synthetic coefficients unrelated to the pendulum."""
import json
import unittest

import numpy as np

from free_fit import Law, SIZE
from scaling_fit import Scaling, fit


def toy(lengths):
    x, y = lengths
    w = np.zeros((SIZE, 2))
    w[13, 0] = 5.*x**.825*y**-1.35
    w[27, 1] = -3.*x**1.6*y**.45
    w[49, 0] = 2.*w[13, 0]-.5*w[27, 1]
    w[78, 1] = -4.
    return Law(w, 6, .32)


class ScalingTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(12300421).uniform(.7, 1.3, (17, 2))
        self.laws = [toy(z) for z in self.x]

    def test_unseen_geometry_and_mixed_coefficient(self):
        model = fit(self.x, self.laws)
        np.testing.assert_allclose(model.powers[13, 0], [.825, -1.35], atol=1.e-10)
        np.testing.assert_allclose(model.powers[27, 1], [1.6, .45], atol=1.e-10)
        self.assertTrue(np.isnan(model.powers[49, 0]).all())
        self.assertTrue(np.isnan(model.powers[0, 0]).all())
        restored = Scaling(**json.loads(json.dumps(model.export(), allow_nan=False)))
        for point in ([.61, 1.42], [1.42, .64]):
            predicted = restored.predict(point)
            np.testing.assert_allclose(predicted.weights, toy(point).weights, atol=1.e-10)
            self.assertEqual(predicted.index, 6)
            self.assertEqual(predicted.factor, .32)
            np.testing.assert_array_equal(predicted.weights, model.predict(point).weights)
            linear = model.linear(point)
            self.assertAlmostEqual(linear.weights[78, 1], -4.)
            self.assertEqual(np.count_nonzero(linear.weights), 4)
            self.assertGreater(abs(linear.weights[13, 0]-predicted.weights[13, 0]), .1)

    def test_each_axis_is_inferred(self):
        a = fit(self.x, self.laws)
        b = fit(self.x[:, ::-1]*[10., 1.e-3], self.laws)
        np.testing.assert_allclose(b.powers[13, 0], a.powers[13, 0, ::-1], atol=1.e-10)
        np.testing.assert_allclose(b.predict([12., .0008]).weights,
                                   a.predict([.8, 1.2]).weights, atol=1.e-10)

    def test_rejects_stray_terms_and_bad_sources(self):
        weights = np.ones((SIZE, 2))
        self.laws[0] = Law(weights, 6, -.42)
        self.laws[1] = Law(weights*100., 5, .55)
        self.laws[2] = Law(weights*0., 6, .32)
        a = fit(self.x, self.laws)
        point = [.93, .89]
        self.assertEqual(a.index, 6)
        self.assertEqual(a.factor, .32)
        np.testing.assert_allclose(a.predict(point).weights, toy(point).weights, atol=1.e-10)

    def test_input_checks(self):
        for lengths in (self.x[:-1], -self.x, self.x*np.nan, np.ones_like(self.x)):
            with self.assertRaises(ValueError):
                fit(lengths, self.laws)
        a = fit(self.x, self.laws)
        for point in ([1.], [0., 1.], [np.nan, 1.]):
            with self.assertRaises(ValueError):
                a.predict(point)
