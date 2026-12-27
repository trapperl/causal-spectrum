"""Development checks. Floating point is confined to simulated rendering."""
import json
import math
import unittest

import numpy as np

import body_camera
import body_spectrum_eye as eye


def render(tick):
    return body_camera.frame(int(tick) * math.tau / 4096)


class EyeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = list(range(4, 4096, 8))
        cls.images = np.array([render(t) for t in cls.labels])
        cls.model = eye.fit(cls.images[::-1], cls.labels[::-1])

    def test_calibration_and_separating_witnesses(self):
        audit = self.model.audit()
        json.dumps(audit)
        for image, label in zip(self.images, self.labels):
            self.assertEqual(self.model.observe(image), label)
        flat = self.images.reshape(512, -1)
        self.assertEqual(audit['pixel_classes'], len(set(map(bytes, flat.T))))
        codes = [()] * 512
        unresolved = 512 * 511
        for pixel, gain, witness in zip(audit['probe_pixels'], audit['ordered_pairs_separated'],
                                        audit['witness_labels_and_bytes'], strict=True):
            a, b, x, y = witness
            i, j = self.labels.index(a), self.labels.index(b)
            self.assertEqual(codes[i], codes[j])
            self.assertEqual((flat[i, pixel], flat[j, pixel]), (x, y))
            self.assertNotEqual(x, y)
            codes = [code + (int(v),) for code, v in zip(codes, flat[:, pixel])]
            counts = {}
            for code in codes:
                counts[code] = counts.get(code, 0) + 1
            remaining = sum(n * (n-1) for n in counts.values())
            self.assertEqual(unresolved - remaining, gain)
            unresolved = remaining
        self.assertEqual(unresolved, 0)

    def test_unseen_ticks(self):
        errors = []
        for tick in range(4096):
            if tick % 8 == 4:
                continue
            estimate = self.model.observe(render(tick))
            self.assertIs(type(estimate), int)
            errors.append(abs((estimate - tick + 2048) % 4096 - 2048))
        self.assertLess(sum(errors), len(errors))
        self.assertLessEqual(max(errors), 8)

    def test_probe_ablation(self):
        # Erase just the selected distinctions on a fixed calibration subset.
        pixels = self.model.audit()['probe_pixels']
        wrong = 0
        for image, tick in zip(self.images[::8], self.labels[::8]):
            damaged = image.copy()
            damaged.reshape(-1)[pixels] = 0
            wrong += self.model.observe(damaged) != tick
        self.assertGreater(wrong, 32)

    def test_unsupported_inputs(self):
        with self.assertRaises(ValueError):
            self.model.observe(self.images[0].astype(np.int16))
        with self.assertRaises(ValueError):
            eye.fit(self.images, self.labels[::-1][1:] + [4])
        with self.assertRaises(ValueError):
            eye.fit(np.zeros_like(self.images), self.labels)


if __name__ == "__main__":
    unittest.main()
