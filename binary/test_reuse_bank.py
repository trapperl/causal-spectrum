"""Exact equivalence, action order and source boundaries for saved rules."""
from collections import Counter
import gzip
from itertools import combinations
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from discovery_equiv import difference, size
from reuse_bank import DEFAULT, build, canonical
from sense_world import SEEDS


ZERO = {'next': [[0, 0, 0]], 'out': [0]}
ONE = {'next': [[0, 0, 0]], 'out': [1]}


class ReuseBankTests(unittest.TestCase):
    def test_unreachable_and_redundant(self):
        machine = {'next': [[2, 0, 1], [2, 0, 1], [1, 0, 2], [3, 3, 3]],
                   'out': [0, 1, 1, 0]}
        merged = {'next': [[1, 0, 1], [1, 0, 1]], 'out': [0, 1]}
        self.assertEqual(canonical(machine), merged)
        self.assertEqual(canonical(ONE), ONE)
        self.assertNotEqual(canonical(ONE), canonical(ZERO))
        swapped = {'next': [[0, 1, 1], [0, 1, 1]], 'out': [0, 1]}
        self.assertNotEqual(canonical(swapped), merged)

    def test_canonical_under_renaming(self):
        rng = Random(88641)
        for n in range(1, 15):
            for _ in range(9):
                edges = [[rng.randrange(n) for _ in range(3)] for _ in range(n)]
                labels = [rng.randrange(2) for _ in range(n)]
                source = dict(next=edges, out=labels)
                order = [0]+rng.sample(range(1, n), n-1)
                renamed = dict(next=[[order.index(v) for v in edges[u]] for u in order],
                               out=[labels[u] for u in order])
                small = canonical(source)
                self.assertEqual(small, canonical(renamed))
                self.assertEqual(small, canonical(small))
                self.assertIsNone(difference(small, source))
                self.assertEqual(len(small['out']), size(source))

    def test_strict_inputs_and_ranking(self):
        duplicate = {'next': [[1, 0, 0], [0, 1, 1]], 'out': [0, 0]}
        new = lambda rule: {'model': dict(status='new', rule=rule)}
        # A lone world with many copies must not outrank independent worlds.
        rows = [[new(ONE)]*6+[new(duplicate)], [new(ZERO)], [], [], []]
        with TemporaryDirectory(dir='.') as folder:
            for seed, records in zip(SEEDS, rows, strict=True):
                with gzip.open(Path(folder)/f'traces-{seed}.jsonl.gz', 'wt') as stream:
                    for record in records+[{'model': {'status': 'open'}},
                                           {'model': {'status': 'old'}}]:
                        stream.write(json.dumps(record)+'\n')
            bank = build(folder)
        self.assertEqual(bank, dict(n=8, entries=[
            dict(rule=ZERO, worlds=list(SEEDS[:2]), count=2),
            dict(rule=ONE, worlds=[SEEDS[0]], count=6)]))

    def test_frozen_bank(self):
        bank = json.loads(DEFAULT.read_text())
        entries = bank['entries']
        self.assertEqual((bank['n'], len(entries)), (569, 139))
        self.assertEqual(sum(row['count'] for row in entries), bank['n'])
        self.assertEqual(Counter(len(row['worlds']) for row in entries),
                         Counter({1: 90, 2: 3, 3: 4, 4: 22, 5: 20}))
        for row in entries:
            self.assertEqual(row['worlds'], sorted(set(row['worlds'])))
            self.assertEqual(canonical(row['rule']), row['rule'])
        for left, right in combinations(entries, 2):
            self.assertIsNotNone(difference(left['rule'], right['rule']))


if __name__ == '__main__':
    unittest.main()
