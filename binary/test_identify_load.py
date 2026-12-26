"""Check that payload calibration uses pixel evidence and generalizes locally."""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import av_camera
import gravity_control
import identify_load as load
import pend_discover
from trio_arm import NOMINAL


MODEL = Path(__file__).resolve().parents[1]/'results/spectrum/av/model.json'


class Payload(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(MODEL.read_bytes())
        cls.fit = json.loads(json.dumps(load.fit(cls.model), allow_nan=False))

    def test_only_frames_and_commands_enter_calibration(self):
        frames, u = next(load.clips(34942, count=96))
        self.assertEqual(frames.shape, (96, 5, 64, 64, 3))
        self.assertEqual(frames.dtype, np.uint8)
        with (patch.object(pend_discover, 'step', side_effect=AssertionError),
              patch.object(av_camera, 'frame', side_effect=AssertionError)):
            def fit(columns):
                return load.learn(self.model['camera'], [(frames[:, columns], u)])
            forward = fit([0, 1, 2, 3, 4])
            reverse = fit([0, 1, 2, 4, 3])
            blank = fit([0, 1, 2, 2, 2])
        for key, other in [('slope', 'light'), ('light', 'slope')]:
            np.testing.assert_allclose(forward[key], reverse[other], atol=1.e-12)
            np.testing.assert_array_equal(blank[key], np.zeros((2, 5)))
            self.assertGreater(np.linalg.norm(forward[key]), .25)

    def test_reject_uninformative_or_malformed_calibration(self):
        frames, u = next(load.clips(8707, count=12))
        camera = self.model['camera']
        for inputs in [(frames[:, :-1], u), (frames, u[:-1]), (frames, u*np.nan),
                       (frames, np.zeros_like(u))]:
            with self.assertRaises(ValueError):
                load.learn(camera, [inputs])

    def test_unseen_rates_and_intermediate_loads(self):
        # The evaluator alone uses the true rate changes. For uncalibrated
        # masses an in-sample projection measures the best possible residual
        # of the basis, independently of online coefficient selection.
        n = 4096
        rng = np.random.default_rng(47511)
        z = rng.uniform(-1., 1., (n, 4))*[.06, .06, .6, .8]
        u = rng.integers(-12, 13, n)/4
        x = np.column_stack((z, u))
        base = gravity_control.predict(self.model['rig'], z, u, 1.)[:, 2:]
        def observed(mass):
            params = np.r_[mass, NOMINAL[1:]]
            return pend_discover.step(params, pend_discover.LENGTHS, z, u)[:, 2:]
        normal = observed(.45)
        for key, masses in [('slope', (1.05, .90, .70)), ('light', (.13, .20, .35))]:
            basis = x@np.array(self.fit[key]).T
            last = 1.1
            for mass in masses:
                truth = observed(mass)
                delta = truth-normal
                coefficient = (basis*delta).sum()/(basis*basis).sum()
                self.assertTrue(0. < coefficient < last)
                last = coefficient
                residual = np.linalg.norm(coefficient*basis-delta)/np.linalg.norm(delta)
                self.assertLess(residual, .15)
                if mass == masses[0]:
                    self.assertAlmostEqual(coefficient, 1., delta=.01)
                    rms = np.sqrt(np.mean((base+basis-truth)**2, axis=0))
                    self.assertTrue(np.all(rms < [.0015, .0025]))


if __name__ == '__main__':
    import unittest
    unittest.main()
