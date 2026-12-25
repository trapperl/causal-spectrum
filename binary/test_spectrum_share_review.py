"""Rebuild the published scorecard and replay both trained books."""
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase

import numpy as np

import spectrum_share_check as check
import spectrum_share_review as review
import spectrum_share_demo as demo
import spectrum_xor as joint
import spectrum_xor_worlds as env


ROOT = Path(__file__).resolve().parents[1]/'results/spectrum/share/xor'


def load(name):
    return json.loads((ROOT/(name+'.json')).read_bytes())


class Review(TestCase):
    def test_selection(self):
        mixed, original = review.review(ROOT.parent)
        self.assertEqual(mixed, json.loads((ROOT.parent/'summary.json').read_bytes()))
        self.assertIsNone(original)
        results, record = review.review(ROOT, True)
        self.assertEqual(results, load('summary'))
        self.assertEqual(record, load('example'))
        self.assertEqual(record['rows']['pair']['errors'], 0)
        self.assertTrue(all(record['rows'][a]['errors'] for a in ('a', 'b', 'silent')))
        self.assertTrue(all(c == '1' or v == '0'
                            for c, v in zip(record['check'], record['relation'], strict=True)))

    def test_additional_examples(self):
        display = demo.record(ROOT)
        self.assertEqual(len(display['repairs']), 2)
        for repair in display['repairs']:
            rows = repair['rows']
            self.assertEqual(set(rows), set(check.ARMS) | {'ties_a', 'ties_b'})
            for arm, row in rows.items():
                self.assertGreater(row['cpu_ms'], 0)
                self.assertEqual(row['errors'] == 0, arm in ('pair', 'central'))
                self.assertEqual(row['here'], min(8, row['spare_before']+5))
            self.assertTrue(all(rows[arm]['spare_before'] == 1 for arm in ('ties_a','ties_b')))
        with self.assertRaises(ValueError):
            demo.record(ROOT, (78535002, 11))

    def test_models(self):
        record = load('checkpoints')
        seed = record['seed']
        example = load('example')
        self.assertEqual(seed, example['batch'])
        self.assertEqual(record['composition'], 'xor')
        a, b = [check._restore(bytes.fromhex(record[k]), joint.Station) for k in ('A.csb', 'B.csb')]
        packet = bytes.fromhex(record['rule.csr'])
        self.assertEqual(packet, b.book.world('source').export_rule())
        self.assertEqual(packet, a.received)
        batch = load(f'batch-{seed}')['pair']
        self.assertEqual(len(a.dumps())+len(b.dumps()), batch['after_bytes'])
        for station, who, role in [(a, 'a', 412), (b, 'b', 414)]:
            check._source_replay(station, 'source', env.source(seed, who), seed, role)
        tasks = list(env.targets(seed))
        raw = a.dumps()
        for i, (task, row) in enumerate(zip(tasks, batch['rows'], strict=True)):
            snapshot, counts = a.recall(i)
            path = snapshot.forecast(task.start, map(int, row['commands']))
            self.assertEqual(sha256(path.tobytes()).hexdigest(), row['forecast'])
            self.assertEqual(int(snapshot.measured.sum()), row['resets']*144)
            if i+1 == example['target']:
                self.assertTrue(np.all(counts == 1))
                np.testing.assert_array_equal(snapshot.links, task.links)
                self.assertEqual(list(map(review.bits, path)), example['rows']['pair']['path'])
        rows = [r.copy() for r in batch['rows']]
        check._without(raw, tasks, rows, packet, joint.Station)
        self.assertEqual(rows, batch['rows'])
        a.withdraw()
        i = example['target']-1
        self.assertEqual([p.tolist() for p in a._library(i).patterns], example['fallback'])
        a.offer(packet)
        self.assertEqual(a.dumps(), raw)
