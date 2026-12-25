"""Learned dynamics, full swing, held posture and browser parity."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

import bridge_rig as rig
import free_control
import free_plan


class Rig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(json.dumps(rig.train(4021), allow_nan=False))

    def test_checkpoint_and_held_out_transitions(self):
        self.assertLess(self.model['residual'], .005)
        self.assertEqual(np.shape(self.model['path']), (161, 4))
        self.assertEqual(np.shape(self.model['gain']), (161, 4))
        self.assertEqual(np.shape(self.model['bias']), (161,))
        np.testing.assert_allclose(self.model['path'][0], free_plan.DOWN)
        np.testing.assert_allclose(self.model['path'][-1], 0.)
        rng = np.random.default_rng(6590)
        state = rng.uniform(-1., 1., (128, 1, 4))*[np.pi, np.pi, 10., 10.]
        u = np.array([-5., 0., 5.])
        actual = rig.plant(state, u)
        pred = rig.predict(self.model, state, u)
        self.assertEqual(pred.shape, (128, 3, 4))
        # Sensitive to the velocity changes, even for fast moving bodies.
        error = np.linalg.norm((pred-actual)[..., 2:], axis=(0, 1))
        change = np.linalg.norm((actual-state)[..., 2:], axis=(0, 1))
        self.assertTrue(np.all(error < .01*change))
        self.assertGreater(float(np.max(error)), 0.)

    def test_angles_wrap_and_control_is_unclipped(self):
        z = np.array([.16, -.19, -.6, .3])
        times = np.array([0, 14, 108, 160, 300])
        out = rig.desired(self.model, z, times)
        np.testing.assert_allclose(out, [rig.desired(self.model, z, int(t)) for t in times])
        np.testing.assert_allclose(out[:3], rig.desired(self.model, z, times[:3].astype('i1')))
        np.testing.assert_allclose(out, rig.desired(self.model, z+[2*np.pi, -4*np.pi, 0, 0], times))
        self.assertEqual(out[-1], out[-2])
        self.assertGreater(abs(out).max(), 5.)
        for bad in (-1, True, 1.2):
            with self.assertRaises(ValueError):
                rig.desired(self.model, z, bad)
        with self.assertRaises(ValueError):
            rig.predict(self.model, [0., 0.], 1.)

    def test_swing_with_sensor_noise_and_mid_launch_kick(self):
        rng = np.random.default_rng(67042)
        n = 32
        z = np.tile(free_plan.DOWN, (n, 1))
        noise = rng.normal(size=(260, n, 4))*free_control.SENSOR
        kick = rng.uniform(.2, .55, (n, 2))*rng.choice([-1, 1], (n, 2))
        kick[:n//2] = 0.
        for t in range(260):
            if t == 80:
                z[:, 2:] += kick
            u = rig.desired(self.model, z+noise[t], t)
            z = rig.plant(z, np.clip(np.rint(4*u)/4, -5., 5.))
            self.assertTrue((free_control.speed(z) <= 25.).all())
            if t >= 159:
                self.assertTrue((free_control.tilt(z) <= .35).all())
            if t >= 210:
                self.assertTrue((free_control.tilt(z) <= .08).all())

    def test_upright_regulation(self):
        rng = np.random.default_rng(3079)
        z = rng.uniform(-1., 1., (32, 4))*[.05, .05, .12, .12]
        z[:, 1] -= z[:, 0]
        for t in range(160, 360):
            sensed = z+rng.normal(size=z.shape)*free_control.SENSOR
            request = rig.desired(self.model, sensed, t)
            z = rig.plant(z, np.clip(np.rint(4*request)/4, -5., 5.))
            self.assertTrue((free_control.tilt(z) <= .35).all())
            if t >= 310:
                self.assertTrue((free_control.tilt(z) <= .08).all())

    @unittest.skipUnless(shutil.which('node'), 'Requires Node')
    def test_browser_parity(self):
        source = Path(rig.__file__).with_suffix('.js').read_text() + """
        const [rig, cases] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
        const rows = cases.map(([z,u,t]) => [
            BridgeRig.desired(rig,z,t), ...BridgeRig.predict(rig,z,u), ...BridgeRig.plant(z,u)
        ]);
        console.log(JSON.stringify(rows));
        """
        rng = np.random.default_rng(218)
        z = rng.uniform(-1, 1, (260, 4))*[8., 8., 15., 15.]
        u = rng.integers(-20, 21, len(z))/4
        cases = [[state, command, i] for i, (state, command) in
                 enumerate(zip(z.tolist(), u.tolist(), strict=True))]
        result = subprocess.check_output(['node', '-e', source], text=True,
                                         input=json.dumps([self.model, cases]))
        expected = np.column_stack((rig.desired(self.model, z, np.arange(260)),
                                    rig.predict(self.model, z, u), rig.plant(z, u)))
        np.testing.assert_allclose(json.loads(result), expected, rtol=1.e-12, atol=1.e-11)
