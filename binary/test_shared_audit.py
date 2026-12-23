"""Check that altered aggregates are detected after a sorted JSON round trip."""
import json
import unittest

import shared_audit
import shared_digits
import shared_letters
import shared_sand
import shared_tables


class Audit(unittest.TestCase):
    def _record(self, study, adapter):
        data = adapter.run('smoke', 7144, lambda name, *args: shared_tables.fit(*args))
        result = json.loads(json.dumps(data, sort_keys=True))
        shared_audit.verify(study, 'smoke', result)
        return result

    def test_digit_pairs(self):
        r = self._record('070', shared_digits)
        r['paired_vs_joint']['single']['joint_only'] += 1
        with self.assertRaises(ValueError):
            shared_audit.verify('070', 'smoke', r)

    def test_character_counts(self):
        r = self._record('071', shared_letters)
        r['methods']['joint']['documents'][r['test_files'][0]]['bits_per_char'] += .01
        with self.assertRaises(ValueError):
            shared_audit.verify('071', 'smoke', r)

    def test_world_swap(self):
        r = self._record('072', shared_sand)
        r['swap']['left']['se'] += .001
        with self.assertRaises(ValueError):
            shared_audit.verify('072', 'smoke', r)
