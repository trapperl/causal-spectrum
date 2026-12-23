"""Check the exploration against per-block published counts and the displayed replay."""
import json
from pathlib import Path
import unittest

import numpy as np

import decompose_cumulative as dec
import record_cumulative as replay


HERE = Path(__file__).resolve().parent


class DecompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.model, _, _, cls.base = replay.read()
        cls.analysis = json.loads((HERE/'cumulative-results'/'decomposition.json').read_text())
        html = (HERE/'cumulative-lab.html').read_text(encoding='utf-8')
        cls.tape = json.loads(html.split(replay.MARKER)[1].split('</script>')[0])

    def test_public_curve_checks(self):
        a = self.analysis
        self.assertEqual(a, dec.summarize(a['blocks']))
        self.assertEqual(a['curves'], self.tape['curves'])
        for i, row in enumerate(a['blocks']):
            self.assertEqual(row['base'], self.base+100*i)
            scores = dict(zip(self.data['score_columns'], self.data['block_scores'][i]))
            for j, c in zip((0, 2, 4), row['counts']):
                self.assertEqual(c['live'], scores[f'panel{j}/live'])
                self.assertEqual(c['mixtures'], scores[f'mix{j}/live'])
                self.assertEqual(c['live'], c['pure']+c['mixtures'])
                if j == 0:
                    self.assertEqual(c['no_pairs'], c['live'])
        for k in ('mean', 'se'):
            key = 'gain' if k == 'mean' else k
            self.assertAlmostEqual(a['curves']['live']['second_difference'][k],
                                   2*self.data['paired']['acceleration/end-start'][key], places=7)

    def test_replay_identifies_the_saved_equations(self):
        scores = dict(zip(self.data['score_columns'], self.data['block_scores'][0]))
        reconstructed = dec.analyze(self.base, self.tape, scores)
        block = self.analysis['blocks'][0]
        self.assertEqual(reconstructed['counts'], block['counts'])
        for k, x in reconstructed['best_absolute_cosine'].items():
            self.assertAlmostEqual(x, block['best_absolute_cosine'][k], places=10)
        ops = {}
        for e in self.tape['events']:
            if e['removed']:
                del ops[e['removed']]
            if e['op']:
                ops[e['id']] = e['op']
        self.assertEqual(list(ops), [row['id'] for row in self.model['slots']])
        for row in self.model['slots']:
            op = ops[row['id']]
            self.assertEqual(op['denom'], row['op']['denom'])
            np.testing.assert_allclose(op['coef'], row['op']['coef'], rtol=0, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
