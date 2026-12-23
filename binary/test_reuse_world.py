"""Check the independently sampled transfer tasks by direct sequence replay."""
from itertools import product
import json
import unittest

import numpy as np

from discovery_box import FAMILIES, box
from reuse_world import SEEDS, _motif_edges, target


def response(m, word):
    state = 0
    for symbol in word:
        state = m['next'][state][symbol]
    return m['out'][state]


class ReuseWorldTests(unittest.TestCase):
    def test_all_interactions_and_component_choices(self):
        gates = (lambda x,y: x and y, lambda x,y: x or y, lambda x,y: x != y,
                 lambda x,y: x and not y, lambda x,y: y and not x)
        choices, operations = set(), set()
        for seed in SEEDS:
            for index in range(12):
                rng = np.random.default_rng([88601, seed, index])
                i, j = rng.choice(4, 2, replace=False)
                op = int(rng.integers(5))
                choices.add((i, j))
                operations.add(op)
                left = box(FAMILIES[i], seed, 2*index)
                right = box(FAMILIES[j], seed, 2*index+1)
                self.assertEqual(target('repeat', seed, index), left)
                m = target('pair', seed, index)
                for word in product(range(3), repeat=5):
                    expected = gates[op](response(left, word), response(right, word))
                    self.assertEqual(response(m, word), expected)
        self.assertEqual(operations, set(range(5)))
        self.assertEqual(choices, {(i,j) for i in range(4) for j in range(4) if i!=j})

    def test_matched_exception_on_exact_suffix(self):
        for seed in SEEDS:
            i = 17
            pair, near = (target(f, seed, i) for f in ('pair', 'near'))
            rng = np.random.default_rng([88602,seed,i])
            pattern = tuple(rng.integers(3, size=4))
            for n in range(8):
                exceptions = 0
                for w in product(range(3), repeat=n):
                    delta = response(pair, w) ^ response(near, w)
                    self.assertEqual(delta, int(w[-4:]==pattern))
                    exceptions += delta
                self.assertEqual(exceptions, 0 if n<4 else 3**(n-4))

    def test_motif_overlap(self):
        for pattern in product(range(3), repeat=4):
            edges = _motif_edges(pattern)
            state = 0
            history = ()
            for a in pattern*3 + (2,0,1) + pattern:
                state = edges[state][a]
                history += (a,)
                self.assertEqual(state==4, history[-4:]==pattern)

    def test_random_table_has_reachable_one(self):
        sizes = set()
        for seed in SEEDS:
            for i in range(12):
                m = target('unrelated', seed, i)
                n = len(m['out'])
                sizes.add(n)
                reachable = {0}
                for _ in range(n):
                    reachable.update({j for s in reachable for j in m['next'][s]})
                self.assertEqual({m['out'][j] for j in reachable}, {0,1})
        self.assertEqual(sizes, set(range(5,11)))

    def test_replay_is_order_independent(self):
        families = ('pair','near','repeat','unrelated')
        saved = {k:target(k, 62, 8) for k in families}
        for k in reversed(families):
            m = target(k, 62, 8)
            self.assertEqual(m, json.loads(json.dumps(saved[k])))
            self.assertEqual(m['out'][0], 0)
            m['next'][0][0] = -1
            self.assertEqual(target(k, 62, 8), saved[k])
        for args in [('unknown',61,0), ('near',True,2), ('pair',-1,3), ('repeat',62,.5)]:
            with self.assertRaises(ValueError):
                target(*args)


if __name__ == '__main__':
    unittest.main()
