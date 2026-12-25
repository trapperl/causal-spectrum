"""Independent physics checks of the frozen map, gain table and local holds."""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import av_model
import bridge_rig
import gravity_control as control
import pend_discover
from trio_arm import NOMINAL


MODEL = Path(__file__).resolve().parents[1]/'results/spectrum/av/model.json'
SCALES = np.array([-1.65, -1., -.77, -.5, -.25, .25, .5, .73, 1., 1.65])


def plant(z, u, scale):
    return pend_discover.step(NOMINAL, pend_discover.LENGTHS, z, u, gravity=9.81*scale)


class LearnedFeedback(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = json.loads(MODEL.read_bytes())['rig']
        cls.law = control.Feedback(cls.rig)

    def test_rescaled_forecasts_against_physics(self):
        rng = np.random.default_rng(237)
        z = rng.uniform(-1., 1., (128, 1, 4))*[np.pi, np.pi, 10., 10.]
        before = z.copy()
        u = rng.uniform(-5., 5., (128, 1))
        expected = plant(z, u, SCALES)
        prediction = control.predict(self.rig, z, u, SCALES)
        np.testing.assert_array_equal(z, before)
        np.testing.assert_array_equal(prediction[:, -2:-1], bridge_rig.predict(self.rig, z, u))
        err = np.linalg.norm(prediction[..., 2:]-expected[..., 2:], axis=(0, 2))
        scale = np.linalg.norm(expected[..., 2:]-z[..., 2:], axis=(0, 2))
        self.assertTrue((err < .002*scale).all())
        # Gravity is extracted from the learned model. A zero field still
        # leaves the centrifugal, viscous and motor responses.
        zero = control.predict(self.rig, z, u, 0.)
        np.testing.assert_allclose(zero, (prediction[:, 1:2]+prediction[:, -2:-1])/2)
        self.assertGreater(np.max(abs(zero-z)), 1.)

    def test_lookup_is_bounded_and_preserves_the_original_model(self):
        before = json.dumps(self.rig)
        with (patch.object(bridge_rig, '_bench', side_effect=AssertionError),
              patch.object(pend_discover, 'step', side_effect=AssertionError)):
            table = control.Feedback(self.rig)
            out = table(SCALES.reshape(2, 5))
            control.predict(self.rig, [.1, .1, 1., 1.], 1., -.77)
        self.assertEqual(json.dumps(self.rig), before)
        self.assertEqual(out.shape, (2, 5, 4))
        np.testing.assert_array_equal(table(1.), self.rig['gain'][-1])
        np.testing.assert_array_equal(table([.001, 2., -2.]), table([.2, 1.65, -1.65]))
        self.assertTrue(np.isfinite(table(0.)).all())
        np.testing.assert_allclose(table(-.775), .5*(table(-.8)+table(-.75)))
        np.testing.assert_allclose(table(-.8), control.feedback(self.rig, -.8))
        with self.assertRaises(ValueError):
            table(np.nan)

    def test_local_stability_independent_complex_step(self):
        # Differentiate the evaluation plant only here, independently of
        # the centered differences the controller takes on the learned map.
        d = np.eye(5)*1.e-15j
        for ratio in SCALES:
            jac = plant(d[:, :4], d[:, 4], ratio).imag.T*1.e15
            def radius(gain):
                closed = jac[:, :4]+np.outer(jac[:, 4], gain)
                return abs(np.linalg.eigvals(closed)).max()
            self.assertLess(radius(self.law(ratio)), 1.)
            if ratio < 0:
                self.assertGreater(radius(self.rig['gain'][-1]), 1.)

    def test_quantized_closed_loop_holds_if_scale_is_known(self):
        # Isolate feedback quality with exact state. The hidden-switch
        # experiment separately tests perception and online identification.
        rng = np.random.default_rng(4395)
        z = rng.uniform(-1., 1., (64, len(SCALES), 4))*[.03, .03, .07, .07]
        z[..., 1] -= z[..., 0]
        gain = self.law(SCALES)
        for t in range(300):
            requested = (gain*z).sum(-1)
            u = np.rint(4*np.clip(requested, -5., 5.))/4
            z = plant(z, u, SCALES)
            self.assertLess(np.max(abs(av_model.absolute(z))), .35 if t < 250 else .08)
