from copy import deepcopy
from itertools import product
import json
from unittest import TestCase

import timing123 as check


class Timing(TestCase):
    def test_paired_world_flips(self):
        for row in ([0, 0], [1, 0, -2, 2], [2, 2, 1, 1, -1], [-1, -2]):
            scores = [sum(terms) for terms in product(*[(d, -d) for d in row if d])]
            r = check.sign_tail(row)
            self.assertEqual(r['net'], sum(row))
            self.assertEqual(r['assignments'], len(scores))
            self.assertEqual(r['at_least'], sum(s >= sum(row) for s in scores))

    def test_pilot_and_tampering(self):
        record = json.loads((check.replay123.FOLDER/'pilot.json').read_bytes())
        study = check.run(record)
        self.assertEqual(len(study['outcome']['rows']), 10)
        self.assertEqual(sum(study['scheduled']['timing'].values()), 9)
        self.assertEqual(sum(row['hit'] for row in study['outcome']['rows']), 1)
        w, t = next((w, t) for w in record['result']['worlds'] for t in w['tasks']
                    if not t['scores']['log']['reached'])
        bad = deepcopy(t)
        bad['scores']['log']['drop'] += 1
        with self.assertRaisesRegex(ValueError, 'First loss'):
            check._case(w, bad, 'outcome')
        t['scores']['outcome']['saved'] ^= 1
        with self.assertRaisesRegex(ValueError, 'Direct rescue'):
            check._case(w, t, 'outcome')
        with self.assertRaisesRegex(ValueError, 'intact'):
            check.run(record)
