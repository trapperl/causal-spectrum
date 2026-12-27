"""Component checks on installed font outlines, no synthetic benchmark scores."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from picture_spectrum import Pictures
from picture_spectrum_run import glyphs
from picture_spectrum_native import Links, _one, _scramble, bitplanes, replay, rgb_image


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            actual = list(glyphs())
        except OSError as exc:
            raise unittest.SkipTest(str(exc))
        cls.tag = ('glyph', 'A')
        train = [(t, a) for held, t, a in actual if not held]
        cls.model = Pictures(np.stack([a for _, a in train]), [t for t, _ in train])
        cls.bank = np.stack([a for t, a in train if t == cls.tag])
        cls.held = np.stack([a for held, t, a in actual if held and t == cls.tag])
        cls.links = Links(cls.model, cls.tag)

    def test_mask_is_hidden_even_if_contents_change(self):
        mask = np.zeros((28, 28), dtype=bool)
        mask[7:14, 7:14] = True
        for slow in (False, True):
            image = self.held[0]
            a, n = self.links.produce(0, slow, image, mask)
            b, m = self.links.produce(0, slow, image ^ mask, mask)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(n, m)
            np.testing.assert_array_equal(a[~mask], image[~mask])

    def test_removal_changes_support_and_control_preserves_marginals(self):
        np.testing.assert_array_equal(_scramble(self.bank).sum(axis=0), self.bank.sum(axis=0))
        culprit = self.model.examples[self.tag][0]
        reduced = Links(self.model, self.tag, culprit)
        for b in range(len(self.model.groups)):
            self.assertEqual(reduced.table.support((b,), 'emit'), len(self.bank)-1)

    def test_slow_separating_questions_replay(self):
        self.assertTrue(self.links.witnesses)
        for b, earlier, i, j, score in self.links.witnesses:
            self.assertLess(earlier, b-1)
            self.assertGreater(score, 0)
            u, v = self.model.codes[i], self.model.codes[j]
            a, z = self.model._roles(u), self.model._roles(v)
            self.assertEqual(a[b-1], z[b-1])
            self.assertNotEqual(a[earlier], z[earlier])
            self.assertNotEqual(u[b], v[b])

    def test_attempts_are_complete_and_repeatable(self):
        row, draws, repairs, masks = _one(self.links, True, self.tag, self.bank, self.held, self.model, 3)
        self.assertEqual(len(draws), 3)
        self.assertEqual(int(masks.sum()), 49)
        self.assertEqual(repairs.shape, self.held.shape)
        self.assertEqual(len(json.loads(json.dumps(row))['source_overlap']), 3)
        np.testing.assert_array_equal(draws[2], self.links.produce(2, True)[0])

    def test_color_bytes_round_trip(self):
        # Codec test only. Use real font measurement bytes, no photo score.
        rgb = np.pad(self.bank[:3].astype(np.uint8) * 255, ((0, 0), (2, 2), (2, 2)))
        np.testing.assert_array_equal(rgb_image(bitplanes(rgb)), rgb.transpose(1, 2, 0))

    def test_native_ablations_on_installed_A_B_C(self):
        records = [item for item in glyphs() if item[1][1] in 'ABC']
        with TemporaryDirectory() as folder:
            out = Path(folder)
            result = replay(records, out, 2, 1, 2)
            self.assertEqual(len(result['totals']), 6)
            for key, scores in result['totals'].items():
                self.assertEqual(scores['generated'], 6)
                self.assertEqual(scores['erased_bits'], 147)
                self.assertLessEqual(scores['named_without_copies'], 6-scores['copied'])
                self.assertTrue((out / (key + '.png')).exists())
                for i in range(3):
                    with np.load(out / f'class-{i:02d}.npz', allow_pickle=False) as bank:
                        self.assertEqual(bank[key].shape, (2, 28, 28))
            json.dumps(result)


if __name__ == '__main__':
    unittest.main()
