"""Check recovery histograms by directly enumerating short histories."""
from itertools import product
import json
import unittest

import numpy as np

from recovery_metrics import merge, summary


def reference(rows):
    times = range(len(rows[0]))
    report = dict(n=len(rows), right=[sum(column) for column in zip(*rows)],
                  ever_wrong=sum(False in row for row in rows),
                  final_wrong=sum(not row[-1] for row in rows),
                  never_right=sum(True not in row for row in rows))
    if not rows[0][0]:
        first = [r.index(True) for r in rows if any(r)]
        stable = [min(i for i in times if all(r[i:])) for r in rows if r[-1]]
        report.update(first=[first.count(i) for i in times],
                      stable=[stable.count(i) for i in times],
                      relapsed=sum(not all(r[r.index(True):]) for r in rows if any(r)))
    return report


class RecoveryMetricTests(unittest.TestCase):
    def test_every_short_trace_and_pooled_counts(self):
        for start in (False, True):
            for length in range(7):
                rows = [(start,) + tail for tail in product((True, False), repeat=length)]
                pooled = {}
                for r in rows:
                    single = summary(np.array([r]))
                    self.assertEqual(single, reference([r]))
                    pooled = merge(pooled, single)
                self.assertEqual(pooled, reference(rows))
                self.assertEqual(json.loads(json.dumps(summary(np.array(rows)))), pooled)

    def test_merge_returns_fresh_lists(self):
        a = summary([[False, True]])
        b = merge({}, a)
        b['first'][1] = 0
        self.assertEqual(a['first'], [0, 1])

    def test_malformed(self):
        for bad in ([], [[]], [True], [[0, 1]], [[[True]]], [[True], [False]]):
            with self.assertRaises(ValueError):
                summary(bad)
        a = summary([[False, True]])
        for bad in ({}, summary([[True, False]]), summary([[False]]),
                    dict(a, n=False), dict(a, first=[0]), dict(a, stable=[0, 0]),
                    dict(a, right=[1, 1]), dict(a, relapsed=-1), dict(a, n=1.5)):
            with self.assertRaises(ValueError):
                merge(a, bad)


if __name__ == '__main__':
    unittest.main()
