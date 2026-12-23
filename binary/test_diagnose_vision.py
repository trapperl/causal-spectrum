"""Independent camera, appearance and causality checks for 013."""
import unittest
from unittest.mock import patch

import numpy as np

import diagnose_vision as camera
import glide_vision as vision


def error(x, y):
    return np.linalg.norm((x - y + 16) % 32 - 16, axis=-1)


class CameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1497300)
        n = 12
        cls.bg = vision.scene(1497300, n)
        discovery = rng.uniform(0., 32., (n, 193, 2))
        cls.detector = vision.fit(vision.render(cls.bg, discovery, rng))
        cls.target = rng.uniform(0., 32., (n, 16, 2))
        cls.target[:, :4] = [[31.88, .09], [0., 0.], [.5, 31.5], [7.6, 31.8]]
        cls.pose = rng.integers(-31, 32, (n, 3))
        cls.pose[:, 0] = np.arange(n) % 4
        cls.pose[0] = 0
        cls.pose[1] = [0, 5, 0]  # 012 camera stress case
        cls.pose[4] = 0
        cls.style = np.repeat([[1., 1.12], [.22, .72], [.42, 1.95]], 4, axis=0)
        cls.changed = cls.style[:, 0] < 1
        cls.movie = camera.render(cls.bg, cls.target, rng, cls.pose, cls.style)

    def test_renderer_matches_012_and_independent_transform(self):
        rng = lambda: np.random.default_rng(1497311)
        standard = np.tile([1., 1.12], (len(self.pose), 1))
        images = vision.render(self.bg, self.target, rng())
        plain = camera.render(self.bg, self.target, rng(), self.pose*0, standard)
        np.testing.assert_array_equal(plain, images, strict=True)
        transformed = camera.render(self.bg, self.target, rng(), self.pose, standard)
        for i, (k, dx, dy) in enumerate(self.pose):
            rotated = np.rot90(images[i], k, axes=(-2, -1))
            np.testing.assert_array_equal(transformed[i], np.roll(rotated, [dy, dx], (-2, -1)))
        expected = vision.encode(self.detector, plain)
        actual = camera.decode(self.detector, plain, self.pose*0, self.changed & False)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b, strict=True)

    def test_separate_pose_and_style_estimates(self):
        result = camera.analyze(self.detector, self.movie)
        truth = (self.pose % [4, 32, 32])[:, None]
        np.testing.assert_array_equal(result['pose'], np.broadcast_to(truth, result['pose'].shape))
        self.assertTrue((result['appearance'] == self.changed[:, None]).all())
        self.assertTrue(result['seen'].all())
        self.assertLess(np.max(error(result['xy'], self.target)), .35)
        self.assertLess(np.median(np.abs(result['style'] - self.style[:, None])), .06)
        # Freeze only the first frame's diagnostics and decode later pixels.
        args = (self.detector, self.movie, result['pose'][:, 0])
        xy, seen = camera.decode(*args, result['appearance'][:, 0])
        np.testing.assert_array_equal(xy, result['xy'])
        np.testing.assert_array_equal(seen, result['seen'])
        fixed, ok = camera.decode(*args, np.zeros_like(self.changed))
        np.testing.assert_array_equal(fixed[~self.changed], xy[~self.changed])
        self.assertGreater(seen.sum(), ok.sum())

    def test_missing_light_keeps_camera_evidence(self):
        style = self.style.copy()
        style[:, 0] = 0.
        blank = camera.render(self.bg, self.target, np.random.default_rng(1497312), self.pose, style)
        result = camera.analyze(self.detector, blank)
        self.assertTrue((result['pose'] == (self.pose % [4, 32, 32])[:, None]).all())
        for key in ('xy', 'seen', 'appearance', 'style'):
            self.assertFalse(result[key].any())

    def test_no_hidden_state_or_future_frames(self):
        single = vision.load(vision.export(self.detector, 9))
        before = self.movie.copy()
        with (patch.object(camera, 'render', side_effect=AssertionError),
              patch.object(vision, '_profile', side_effect=AssertionError),
              patch.object(vision, 'scene', side_effect=AssertionError)):
            batch = camera.analyze(self.detector, self.movie)
            isolated = camera.analyze(single, self.movie[9:10, :1])
        for key in batch:
            np.testing.assert_allclose(batch[key][9:10, :1], isolated[key], atol=1e-10)
        np.testing.assert_array_equal(self.movie, before)

    def test_invalid_settings(self):
        for pose, style in ((self.pose.astype(float), self.style), (self.pose, self.style * -1),
                            (self.pose, self.style[:, 0]), (self.pose[:, :2], self.style)):
            with self.assertRaises(ValueError):
                camera.render(self.bg, self.target, np.random.default_rng(1497313), pose, style)
        with self.assertRaises(ValueError):
            camera.analyze(self.detector, self.movie[:1])
        with self.assertRaises(ValueError):
            camera.decode(self.detector, self.movie, self.pose, self.changed.astype(int))


if __name__ == '__main__':
    unittest.main()
