"""Check the local export contract and the exact Quick Draw row boundaries."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if __package__:
    from .ink_bank import ANIMALS, bank, load_pieces
else:
    from ink_bank import ANIMALS, bank, load_pieces


class PieceImport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name).joinpath('pieces.json')
        self.export = dict(format='causal-spectrum-pieces-v1', source='claude-unforced',
                           training_only=True, integer_only=True,
                           pieces=[[783, i] for i in range(79)])

    def test_order_holes_and_overlaps(self):
        self.path.write_text(json.dumps(self.export), encoding='utf-8')
        self.assertEqual(load_pieces(self.path), tuple((783, i) for i in range(79)))

    def test_attestations_and_shape(self):
        for key in self.export:
            value = self.export.copy()
            del value[key]
            self.path.write_text(json.dumps(value), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_pieces(self.path)
        for change in (dict(source='generated'), dict(training_only=1),
                       dict(integer_only=False), dict(format='other'),
                       dict(pieces=self.export['pieces'][:-1])):
            self.path.write_text(json.dumps(self.export | change), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_pieces(self.path)

    def test_invalid_coordinates_and_ambiguous_json(self):
        valid = json.dumps(self.export)
        for group in ('[]', '[1,1]', '[1,783]', '[true]', '[-1]', '[784]',
                      '[0.0]', '[1e0]', '[NaN]', '["0"]', 'null'):
            with self.subTest(group=group):
                self.path.write_text(valid.replace('[783, 0]', group), encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_pieces(self.path)
        self.path.write_text('{"training_only":false,' + valid[1:], encoding='utf-8')
        with self.assertRaises(ValueError):
            load_pieces(self.path)


class QuickDrawInput(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def storage(self, i):
        return self.folder.joinpath(ANIMALS[i] + '.npy')

    def make_images(self, n):
        # A unique binary row counter, plus boundary markers for flattening,
        # intensity threshold, endianness and class order.
        for i in range(10):
            x = np.zeros((n, 784), dtype=np.uint8)
            ids = np.arange(1, n + 1) + (i << 16)
            for bit in range(20):
                x[:, bit] = ((ids >> bit) & 1) * 100
            x[:, 27] = 99
            x[:, 28] = 100
            x[:, 783] = 255
            np.save(self.storage(i), x if i % 2 else x.reshape(n, 28, 28))

    def test_full_sizes_order_and_threshold(self):
        self.make_images(3448)
        data = bank(self.folder)
        self.assertEqual(list(data), 'bird cat dog frog horse elephant fish giraffe rabbit butterfly'.split())
        for i, pair in enumerate(data.values()):
            order = np.random.default_rng(i).permutation(3448).tolist()
            for pages, selection in zip(pair, [order[1400:3448], order[1000:1128]]):
                self.assertEqual(pages, [(1 << 783) | (1 << 28) | (i << 16) | (j + 1)
                                         for j in selection])
                self.assertTrue(all(type(v) is int for v in pages))

    def test_global_deduplication_training_first(self):
        self.make_images(1464)
        a, b = (np.random.default_rng(i).permutation(1464) for i in (0, 1))
        bird = np.load(self.storage(0)).reshape(1464, 784)
        cat = np.load(self.storage(1))
        # A later class's training example overrides an earlier class's dev
        # duplicate even if intensities differ below the threshold.
        bird[a[1000]] = cat[b[1400]]
        bird[a[1000], 27] = 0
        bird[a[1401]] = bird[a[1400]]
        np.save(self.storage(0), bird)
        rows = bank(self.folder, smoke=True)
        self.assertEqual([len(v) for v in rows['bird']], [63, 7])
        self.assertEqual([len(v) for v in rows['cat']], [64, 8])
        all_pages = [v for pair in rows.values() for pages in pair for v in pages]
        self.assertEqual(len(set(all_pages)), len(all_pages))

    def test_invalid_dtype_shape_short_or_empty(self):
        for dtype, shape in [(np.int8, (1464, 784)), (np.uint8, (1464, 14, 56)),
                             (np.uint8, (1463, 784))]:
            np.save(self.storage(0), np.zeros(shape, dtype=dtype))
            with self.assertRaises(ValueError):
                bank(self.folder, smoke=True)
        self.make_images(1464)
        np.save(self.storage(0), np.zeros((1464, 784), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, 'no unique'):
            bank(self.folder, smoke=True)
