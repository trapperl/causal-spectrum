"""Check the transfer snapshot without requiring the large trace archive."""
from collections import Counter
import json
import unittest

from bias_source import DEFAULT, NEAR, build
from discovery_equiv import difference
from logic_rules import load
from reuse_bench import BANK, tasks
from reuse_policy import combine


class BiasSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = load(BANK)
        cls.records = json.loads(DEFAULT.read_text())
        cls.near = json.loads(NEAR.read_text())

    def test_replay_matches_frozen_proposals(self):
        self.assertEqual(build(), self.records)
        self.assertEqual(build('near'), self.near)
        with self.assertRaises(ValueError):
            build('noise')

    def test_specs_reconstruct_rules_without_target_labels(self):
        rules = [e['rule'] for e in self.bank['entries'] if len(e['worlds']) >= 2]
        for record in self.records + self.near:
            self.assertEqual(set(record), {'seed', 'index', 'spec', 'misses', 'rule'})
            i, j, gate = record['spec']
            self.assertEqual(record['rule'], combine(rules[i], rules[j], gate))

    def test_all_pairs_preserved_even_when_validation_misled(self):
        pairs = [(s, i, t) for s, i, f, t in tasks(self.bank) if f == 'pair']
        self.assertEqual(len(self.records), 100)
        self.assertEqual([(r['seed'], r['index']) for r in self.records],
                         [(s, i) for s, i, _ in pairs])
        counts = Counter((difference(r['rule'], t) is None, r['misses'] <= 1)
                         for r, (_, _, t) in zip(self.records, pairs))
        self.assertEqual(counts, {(True, True): 96, (False, True): 2, (True, False): 2})

    def test_exception_twins_preserve_original_wrong_acceptances(self):
        twins = [(s, i, t) for s, i, f, t in tasks(self.bank) if f == 'near']
        self.assertEqual([(r['seed'], r['index']) for r in self.near],
                         [(s, i) for s, i, _ in twins])
        counts = Counter()
        for pair, near, (s, i, truth) in zip(self.records, self.near, twins):
            self.assertEqual((pair['seed'], pair['index']), (s, i))
            self.assertIsNotNone(difference(near['rule'], truth))
            same = difference(near['rule'], pair['rule']) is None
            counts[near['misses'] <= 1, same] += 1
        self.assertEqual(counts, {(True, True): 86, (True, False): 1,
                                  (False, True): 9, (False, False): 4})


if __name__ == '__main__':
    unittest.main()
