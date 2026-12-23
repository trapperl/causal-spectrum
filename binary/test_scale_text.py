"""077. Document boundaries, recorded curve and integrity."""
from hashlib import sha1
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import lag_core
import lag_text
import scale_text as t


class Scaling(unittest.TestCase):
    def test_examples_match_lag_order_and_reset(self):
        docs = dict(a=bytes(range(256))+b'xyz', b=b'b'*258)
        x, y = t._examples(docs)
        x0, y0 = lag_text._examples(docs.values())
        np.testing.assert_array_equal(x, x0[:, :6])
        np.testing.assert_array_equal(y, y0)
        self.assertEqual(y.tobytes(), b'xyzbb')

    def test_held_out_files(self):
        _, extra, plan = t._plan('full')
        self.assertEqual([(len(a),len(b)) for a,b in plan], [(71,10),(223,10)])
        train, test = plan[1]
        self.assertFalse(set(train) & set(test))
        self.assertEqual(sum(extra[p][0]-256 for p in train), 3567005-610190)
        self.assertEqual(sum(extra[p][0]-256 for p in test), 163853-82366)
        for stage in ('smoke','pilot'):
            seen = [p for pair in t._plan(stage)[2] for names in pair for p in names]
            self.assertEqual(len(seen), len(set(seen)))
            self.assertTrue(set(seen) <= set(plan[0][0]))

    def test_manifest_blob_check(self):
        with TemporaryDirectory() as root, patch.object(t,'EXTRA',Path(root)):
            path = Path(root)/'doc.md'
            data = b'A'*300
            path.write_bytes(data)
            record = {'doc.md': [300, sha1(b'blob 300\x00'+data).hexdigest()]}
            self.assertEqual(t._extra(record, record)['doc.md'], data)
            path.write_bytes(b'B'*300)
            with self.assertRaises(ValueError):
                t._extra(record, record)

    def test_curve_integrity(self):
        seed = 15170277
        # Tiny train-only test with the same file labels and two documents per group.
        def reduced(manifest, names):
            return {k:d[:400] for k,d in read(manifest,names).items()}
        read = lag_text._read
        ex = lag_core.Experiment('cpu')
        with patch.object(lag_text,'_read',reduced):
            r = t.run('smoke', seed, ex)
        t.verify('smoke',seed,r,ex.records,ex.selections)
        self.assertIsNone(r['decision'])
        self.assertEqual(ex.records['dense']['byte_votes_sha256'],
                         ex.records['compact']['votes_sha256'])
        for name, div in t.LEVELS.items():
            self.assertEqual(ex.records[name]['train'], r['train']//div)
        r['paired_vs_largest']['p06']['all']['gain'] += .03
        with self.assertRaises(ValueError):
            t.verify('smoke', seed, r, ex.records, ex.selections)

    def test_ambiguity_uses_exact_contexts(self):
        x = np.zeros((6, 6), np.uint8)
        x[3:, -1] = 255
        y = np.array([1, 1, 2, 4, 4, 4], np.uint8)
        self.assertEqual(t._ambiguity(x, y), dict(contexts=2, multiple_targets=1,
                        ambiguous_rows=3, modal_hits=5, training_ceiling=5/6))

    def test_decisions(self):
        self.assertFalse(t._decision(100, 10, dict(gain=2, se=1))['passed'])
        self.assertTrue(t._decision(100, 10, dict(gain=2.1, se=1))['passed'])
        self.assertFalse(t._decision(100, 11, dict(gain=2.1, se=1))['passed'])
