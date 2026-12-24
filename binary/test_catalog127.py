"""127. Compare partition search with complete observations on small cyclic rows."""
from itertools import combinations, product
import json
from pathlib import Path
from unittest import TestCase

import catalog127 as atlas
from theorem127 import response, subsets


FILE = Path(__file__).resolve().parents[1]/'results/127-anchor/catalog.json'


class Catalogue(TestCase):
    def test_against_all_balanced_partitions_and_grain_choices(self):
        for n in (4, 6, 8):
            pairs = list(combinations(range(1, n), 2))
            full = (1 << n)-1
            works = {}
            for sites in combinations(range(n), n//2):
                mask = sum(1 << i for i in sites)
                works[mask] = {pair for pair in pairs if
                               len({response(n, pair, sites, x) for x in subsets(mask)}) == 1 << (n//2)}
            feasible = {key for mask in works for key in product(works[mask], works[full ^ mask])}
            for a, b in product(pairs, repeat=2):
                found = atlas.solve(n, a, b)
                self.assertEqual(found is not None, (a, b) in feasible, (n, a, b))
                if found is not None:
                    self.assertIn(a, works[found])
                    self.assertIn(b, works[full ^ found])

    def test_catalogue_and_symmetries(self):
        data = json.loads(FILE.read_bytes())
        self.assertEqual(data, atlas.catalog())
        self.assertEqual([data[k] for k in ('ordered', 'possible', 'impossible', 'short_period')],
                         [4356, 4100, 256, 3881])
        table = data['table']
        pairs = atlas.PAIRS
        for i, a in enumerate(pairs):
            self.assertGreaterEqual(table[i][i], 0)
            flip = pairs.index((-a[1], -a[0]))
            for j, b in enumerate(pairs):
                opposite = pairs.index((-b[1], -b[0]))
                self.assertEqual(table[i][j] < 0, table[flip][opposite] < 0)
                self.assertEqual(table[i][j] < 0, table[j][i] < 0)
