"""Independent pixel-only checks for 012, including wraparound and missing cues."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import glide_vision as vision


def distances(a, b):
    return np.linalg.norm((a-b+16) % 32 - 16, axis=-1)


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(70127)
        n = 9  # exercise the final short chunk too
        cls.bg = vision.scene(70127, n)
        heading = rng.normal(0., .22, (n, 192)).cumsum(axis=1)
        velocity = np.stack((np.cos(heading), np.sin(heading)), axis=-1)
        x = (rng.uniform(0., 32., (n, 1, 2)) + velocity.cumsum(axis=1)) % 32
        cls.discovery = vision.render(cls.bg, x, rng)
        cls.model = vision.fit(cls.discovery)
        cls.targets = rng.uniform(0., 32., (n, 64, 2))
        cls.targets[:, :5] = [[31.94, .19], [.05, 31.61], [31.9, 31.72],
                              [0., 0.], [3.18, 24.63]]

    def test_subpixel_accuracy_and_baseline_on_fresh_images(self):
        for gain in (1., .35):
            frames = vision.render(self.bg, self.targets, np.random.default_rng(401), gain)
            xy, seen = vision.encode(self.model, frames)
            self.assertEqual((frames.dtype, xy.dtype, seen.dtype), (np.float32, np.float64, bool))
            self.assertTrue(seen.all())
            self.assertTrue(((xy >= 0) & (xy < 32)).all())
            error = distances(xy, self.targets)
            self.assertLess(np.median(error), .1)
            self.assertLess(np.quantile(error, .99), .2)
            self.assertLess(np.max(error[:, :5]), .25)
            raw = distances(vision.raw(frames), self.targets)
            self.assertLess(error.mean(), raw.mean())

    def test_absent_pulses_remove_all_position_information(self):
        gain = np.resize([1., .35, 0., 0.], self.targets.shape[:2])
        frames = vision.render(self.bg, self.targets, np.random.default_rng(952), gain)
        alternate = (self.targets+11) % 32
        swapped = vision.render(self.bg, alternate, np.random.default_rng(952), gain)
        np.testing.assert_array_equal(frames[gain == 0], swapped[gain == 0])
        xy, seen = vision.encode(self.model, frames)
        np.testing.assert_array_equal(seen, gain > 0)
        self.assertFalse(xy[~seen].any())
        self.assertLess(np.median(distances(xy[seen], self.targets[seen])), .1)

    def test_pixel_only_fit_and_no_future_or_other_world_dependency(self):
        query = vision.render(self.bg, self.targets, np.random.default_rng(140))
        original = self.discovery.copy()
        with (patch.object(vision, 'scene', side_effect=AssertionError),
              patch.object(vision, 'render', side_effect=AssertionError),
              patch.object(vision, '_profile', side_effect=AssertionError)):
            single = vision.fit(self.discovery[2:3])
            self.assertEqual(vision.export(single), vision.export(self.model, 2))
            xy, seen = vision.encode(self.model, query)
            first, visible = vision.encode(single, query[2:3, :1])
            np.testing.assert_array_equal(first, xy[2:3, :1])
            np.testing.assert_array_equal(visible, seen[2:3, :1])
            query[:, 3:] = 0.
            changed, mask = vision.encode(self.model, query)
            np.testing.assert_array_equal(changed[:, :3], xy[:, :3])
            np.testing.assert_array_equal(mask[:, :3], seen[:, :3])
        np.testing.assert_array_equal(self.discovery, original)
        # The inferred background approximates the static scenery without being
        # a copy of any simulator array.
        self.assertFalse(np.array_equal(single['background'], self.bg[2:3]))
        self.assertLess(np.median(np.abs(single['background'] - self.bg[2:3])), .002)

    def test_export_roundtrip_and_schema(self):
        item = vision.export(self.model, 8)
        self.assertEqual(set(item), {'format', 'background', 'template', 'noise', 'threshold'})
        text = json.dumps(item, allow_nan=False)
        self.assertLess(len(text), 32768)
        restored = vision.load(json.loads(text))
        for key in self.model:
            np.testing.assert_array_equal(restored[key], self.model[key][8:9], strict=True)
        observed = vision.encode(restored, self.discovery[8:9])
        expected = vision.encode(self.model, self.discovery)
        for a, b in zip(observed, expected):
            np.testing.assert_array_equal(a, b[8:9])
        for bad in (dict(format='other'), dict(noise=-1.), dict(threshold=float('nan')),
                    dict(background=[0]), dict(template=[]), dict(seed=3)):
            with self.assertRaises(ValueError):
                vision.load({**item, **bad})

    def test_uniform_movie_and_input_checks(self):
        still = np.full((1, 6, 32, 32), .4, np.float32)
        xy, seen = vision.encode(vision.fit(still), still)
        self.assertFalse(seen.any() or xy.any())
        with self.assertRaises(ValueError):
            vision.fit(still[:, :, :-1])
        with self.assertRaises(ValueError):
            vision.encode(self.model, still)
        with self.assertRaises(ValueError):
            vision.render(self.bg, self.targets, np.random.default_rng(1), -1.)
        with self.assertRaises(ValueError):
            vision.render(self.bg[:1], self.targets, np.random.default_rng(1))
        np.testing.assert_array_equal(self.bg, vision.scene(70127, len(self.bg)))


if __name__ == '__main__':
    unittest.main()
