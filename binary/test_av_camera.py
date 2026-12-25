"""RGB-only estimation of two independent absolute rod angles."""
import json
from pathlib import Path
import shutil
import subprocess
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

import av_camera as camera


def error(a, b):
    return (a-b+np.pi) % (2*np.pi)-np.pi


class Camera(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(json.dumps(camera.fit(), allow_nan=False))

    def test_joint_color_location_and_rod_pixels(self):
        image = camera.frame([0., np.pi/2])
        self.assertEqual(image.shape, (64, 64, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertGreater(int(image[16, 32, 0])-int(image[16, 32, 1]), 100)
        self.assertGreater(int(image[16, 44, 1])-int(image[16, 44, 0]), 100)
        for y, x in ((31, 31), (22, 32), (15, 38)):
            self.assertGreater(int(image[y, x, 0]), int(image[0, 0, 0])+45)

    def test_full_turn_and_folded_arm(self):
        rng = np.random.default_rng(42315)
        for extent in (np.pi, .05):
            angles = rng.uniform(-extent, extent, (64, 16, 2))
            seen = camera.observe(self.model, camera.frame(angles))
            self.assertEqual(seen.shape, angles.shape)
            self.assertTrue((np.sqrt(np.square(error(seen, angles)).mean((0, 1))) < .0004).all())
        a = np.arange(128)*np.pi/64
        folded = np.column_stack((a, a+np.pi))
        recovered = camera.observe(self.model, camera.frame(folded))
        self.assertLess(np.max(abs(error(recovered, folded))), .0015)

    def test_small_independent_pixel_noise(self):
        rng = np.random.default_rng(528)
        a = rng.uniform(-np.pi, np.pi, (256, 2))
        image = camera.frame(a)
        noisy = np.clip(np.rint(image+rng.normal(size=image.shape)), 0, 255).astype('u1')
        delta = error(camera.observe(self.model, noisy), a)
        self.assertTrue((np.sqrt(np.mean(delta**2, axis=0)) < .0011).all())

    def test_uses_learned_basis_and_no_renderer(self):
        image = camera.frame([.2, -.7])
        swapped = dict(basis=np.array(self.model['basis'])[:, [1, 0, 3, 2]].tolist())
        with patch.object(camera, 'frame', side_effect=AssertionError):
            np.testing.assert_allclose(camera.observe(self.model, image), [.2, -.7], atol=.001)
            np.testing.assert_allclose(camera.observe(swapped, image), [-.7, .2], atol=.001)

    def test_missing_markers_or_bad_frame(self):
        image = camera.frame([0, 0])
        missing = image.copy()
        missing[:8] = 0
        for data in (np.zeros_like(image), missing, np.stack((image, missing)),
                     image.astype(float), image[:, :-1], [0., 0.]):
            with self.assertRaises(ValueError):
                camera.observe(self.model, data)
        for a in (3., [0., np.nan], [0., 1., 2.]):
            with self.assertRaises(ValueError):
                camera.frame(a)

    @skipUnless(shutil.which('node'), 'Requires Node')
    def test_browser_rgb_and_readout_parity(self):
        source = Path(camera.__file__).with_suffix('.js').read_text() + """
        const [model, cases] = JSON.parse(require('fs').readFileSync(0,'utf8'));
        const assert = require('node:assert/strict');
        assert.throws(()=>AVCamera.observe(model, new Uint8Array(64*64*3)));
        assert.throws(()=>AVCamera.frame([NaN,0]));
        const rows = cases.map(a=>{
            const rgb=AVCamera.frame(a);
            return [Buffer.from(rgb).toString('base64'), AVCamera.observe(model, rgb)];
        });
        console.log(JSON.stringify(rows));
        """
        from base64 import b64decode

        a = np.random.default_rng(134579).uniform(-12., 12., (32, 2))
        a[:4] = [[0., 0.], [np.pi, 0.], [-np.pi/2, 0.], [np.pi/4, 5*np.pi/4]]
        result = subprocess.check_output(['node', '-e', source], text=True,
                                         input=json.dumps([self.model, a.tolist()]))
        frames, seen = zip(*json.loads(result), strict=True)
        expected = camera.frame(a)
        self.assertEqual(b''.join(map(b64decode, frames)), expected.tobytes())
        np.testing.assert_allclose(seen, camera.observe(self.model, expected), atol=1.e-13, rtol=0)
