"""074. Byte preservation, training boundaries, matched readout and decision tests."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import lag_text as ex


class ByteText(unittest.TestCase):
    def test_raw_reversed_history_and_document_reset(self):
        first = bytes(range(256))+b'A\n'
        second = b'1'*256+'Ω'.encode('utf-8')
        x, y = ex._examples([first, second])
        self.assertEqual(x.shape, (4, 256))
        self.assertEqual(x[0].tobytes(), bytes(range(255, -1, -1)))
        self.assertEqual(x[1, 0], ord('A'))
        self.assertEqual(x[2].tobytes(), b'1'*256)
        self.assertEqual(y.tobytes(), b'A\n'+second[-2:])
        changed, _ = ex._examples([first[:-2]+b'B?'])
        np.testing.assert_array_equal(changed[0], x[0])
        self.assertNotEqual(changed[1, 0], x[1, 0])

    def test_pack_and_trigram(self):
        x = np.array([[0, 255, 0], [0, 255, 1], [1, 0, 2]], np.uint8)
        y = np.array([254, 254, 2], np.uint8)
        self.assertEqual(ex._key(x, (0, 1)).tolist(), [255, 255, 256])
        votes = ex._trigram(x, y, np.vstack([x, np.full_like(x[:1], 255)]))
        self.assertEqual(votes.shape, (4, 256))
        self.assertEqual(votes[:, 254].tolist(), [3, 3, 1, 1])
        self.assertEqual(votes[:, 2].tolist(), [1, 1, 2, 1])

    def test_select_before_evaluation_and_free_generation(self):
        prefix = bytes(range(255, -1, -1))
        docs = {'train.md': bytes(range(256))+b'AA', 'a.md': prefix+b'A0', 'b.md': prefix+b'B0'}
        calls, inputs = [], {}
        offsets = (5, 4, 3, 2, 1, 0)

        def read(manifest, names):
            calls.append(('read', names))
            return {name: docs[name] for name in names}

        def select(x, y, depth, seed):
            self.assertEqual(depth, 6)
            self.assertEqual(seed, 5)
            self.assertEqual(x.shape, (2, 256))
            self.assertEqual(y.tobytes(), b'AA')
            calls.append('select')
            return offsets

        class Fixed:
            def __init__(self, name):
                self.name = name

            def scores(self, query):
                inputs.setdefault(self.name, []).append(query.copy())
                return np.ones((len(query), 256), dtype=np.int64)

        def fit(name, x, y, groups, alphabet):
            self.assertEqual(alphabet, 256)
            self.assertEqual(y.tobytes(), b'AA')
            self.assertEqual([len(g) for g in groups], list(range(1, 7)))
            if name == 'learned':
                self.assertEqual(groups[-1], offsets)
            return Fixed(name)

        meta = dict(train_files=['train.md'], test_files=['a.md', 'b.md'])
        with patch.object(ex, '_split', return_value=({}, meta)), patch.object(ex, '_read', side_effect=read):
            result = ex.run('smoke', 5, fit, select)
        self.assertEqual(calls, [('read', ['train.md']), 'select', ('read', ['a.md', 'b.md'])])
        self.assertEqual(result['lags']['learned'], [6, 5, 4, 3, 2, 1])
        self.assertFalse(result['same_as_hand'])
        self.assertEqual(result['novel_count'], 4)
        self.assertIsNone(result['decision'])
        self.assertEqual(result['methods']['learned']['pooled']['bits_per_byte'], 8)
        query, _ = ex._examples([docs['a.md'], docs['b.md']])
        for name in ('learned', 'random', 'hand'):
            np.testing.assert_array_equal(query, inputs[name][0])
        samples = inputs['learned'][1:]
        self.assertEqual(len(samples), 8)
        for a, b in zip(samples, samples[1:]):
            np.testing.assert_array_equal(a[0, :-1], b[0, 1:])
        json.dumps(result, allow_nan=False)

    def test_decision_margin_and_ties(self):
        def scores(k):
            return dict(documents={f: dict(bits_per_byte=k) for f in ex.HOLDOUT})
        data = dict(learned=scores(2), hand=scores(2), random=scores(5), trigram=scores(3))
        result = ex._compare(data, ex.HOLDOUT, True)
        self.assertTrue(result['decision']['passed'])
        self.assertEqual(result['family_sensitivity']['trigram']['n'], 5)
        self.assertEqual(result['paired']['trigram']['gain'], 1)
        data['hand'] = scores(1.89)
        self.assertFalse(ex._compare(data, ex.HOLDOUT, True)['decision']['close_to_hand'])
        data['hand'] = scores(1.91)
        self.assertTrue(ex._compare(data, ex.HOLDOUT, True)['decision']['close_to_hand'])
        data['trigram'] = scores(2)
        self.assertFalse(ex._compare(data, ex.HOLDOUT, True)['decision']['passed'])

    def test_manifest_digest_and_split(self):
        for stage in ('smoke', 'pilot'):
            manifest, meta = ex._split(stage)
            self.assertFalse(set(meta['train_files']+meta['test_files']).intersection(ex.HOLDOUT))
        name = meta['train_files'][0]
        manifest[name] = '0'*64
        with self.assertRaisesRegex(ValueError, 'digest'):
            ex._read(manifest, [name])


if __name__ == '__main__':
    unittest.main()
