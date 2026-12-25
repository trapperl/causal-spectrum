"""Check the sensor, learned camera heads and standalone JavaScript inference."""
import json
import math
from pathlib import Path
import shutil
import subprocess
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

import body_camera as cam


class Camera(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(json.dumps(cam.fit()))

    def test_unseen_poses_and_interpolation(self):
        # Calibration uses even phases. Every sample below is held out.
        interpolation = nearest = 0
        for phase in range(1, 4096, 2):
            image = cam.frame(phase * math.tau / 4096)
            self.assertEqual(cam.observe(self.model, image), phase)
            for_center = ((phase + 32) // 64) * 64
            target = image.astype(np.int32)
            interpolation += int(((target - cam.decode(self.model, phase))**2).sum())
            nearest += int(((target - cam.decode(self.model, for_center))**2).sum())
        self.assertLess(interpolation, nearest // 2)

    def test_label_calibration_and_no_rendering_at_inference(self):
        image = cam.frame(math.pi / 2)
        with patch.object(cam, 'frame', side_effect=AssertionError):
            self.assertEqual(cam.observe(self.model, image), 1024)
            # Changing learned landmarks must change image interpretation.
            centers = self.model['centers']
            rotated = dict(self.model, centers=centers[16:]+centers[:16])
            self.assertEqual(cam.observe(rotated, image), 0)
            np.testing.assert_array_equal(cam.decode(self.model, -1), cam.decode(self.model, 4095))

    def test_invalid_sensor(self):
        for image in (np.zeros((48, 48), 'u1'), np.zeros((1, 48), 'u1'), cam.frame(0).astype(float)):
            with self.assertRaises(ValueError):
                cam.observe(self.model, image)

    @skipUnless(shutil.which('node'), 'JavaScript parity check needs Node')
    def test_browser_parity(self):
        angles = [0, -math.pi / 2, math.pi, math.tau-0.001, -0.21, 2.891, 4.75]
        script = Path(cam.__file__).with_suffix('.js').read_text() + """
        const [m, angles] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
        console.log(JSON.stringify(angles.map(a => {
            const img = frame(a);
            const p = observe(m, img);
            return [Array.from(img), p, Array.from(decode(m, p))];
        })));
        """
        out = subprocess.check_output(['node', '-e', script], input=json.dumps([self.model, angles]),
                                      text=True)
        for angle, (image, phase, decoded) in zip(angles, json.loads(out), strict=True):
            expected = cam.frame(angle)
            np.testing.assert_array_equal(expected.ravel(), image)
            self.assertEqual(cam.observe(self.model, expected), phase)
            np.testing.assert_array_equal(cam.decode(self.model, phase).ravel(), decoded)
