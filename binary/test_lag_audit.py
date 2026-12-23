"""Check serialized score audits using miniature generated data and dummy forecasts."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from lag_audit import verify
import lag_digits
import lag_sand
import lag_text


class Dummy:
    def scores(self, x):
        return np.ones((len(x), 256), np.int64)

    def predict(self, x):
        return x[:, 128].copy()


def fixture(task):
    data = task.run('smoke', 743, lambda *args: Dummy(),
                    lambda x, y, count, seed: tuple(range(count)))
    return json.loads(json.dumps(data, sort_keys=True, allow_nan=False))


class LagAudit(unittest.TestCase):
    def test_digits(self):
        with patch.dict(lag_digits.SIZES, smoke=(160, 100)):
            r = fixture(lag_digits)
            verify('073', 'smoke', r)
            with self.assertRaises(ValueError):
                verify('073', 'smoke', dict(r, decision={'passed': True}))
            row = r['methods']['learned']
            with patch.dict(row, error_bits_le_base64='AAAA'), self.assertRaises(ValueError):
                verify('073', 'smoke', r)
            row['coverage']['99']['risk'] += .01
            with self.assertRaises(ValueError):
                verify('073', 'smoke', r)

    def test_text(self):
        def fake(manifest, names):
            return {name: (b'bytes'+name.encode())*40 for name in names}

        with patch.object(lag_text, '_read', side_effect=fake):
            r = fixture(lag_text)
        verify('074', 'smoke', r)
        with patch.dict(r['paired']['trigram'], gain=999), self.assertRaises(ValueError):
            verify('074', 'smoke', r)
        r['methods']['random']['pooled']['bits_per_byte'] -= 1
        with self.assertRaises(ValueError):
            verify('074', 'smoke', r)

    def test_sand(self):
        with patch.dict(lag_sand.SIZES, smoke=(16, 3, 2, 16)):
            r = fixture(lag_sand)
            verify('075', 'smoke', r)
            with patch.dict(r['paired_vs_learned']['blind']['change_iou'], se=42):
                with self.assertRaises(ValueError):
                    verify('075', 'smoke', r)
            r['methods']['learned']['by_board']['union'][0] += 1
            with self.assertRaises(ValueError):
                verify('075', 'smoke', r)


if __name__ == '__main__':
    unittest.main()
