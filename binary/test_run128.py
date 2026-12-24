"""128. Test the complete runner with synthetic scores and practice worlds only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import numpy as np

import run128 as job


a, h = job.audit, job.h
CODE = '1'*40


class Analysis(unittest.TestCase):
    def test_paired_decisions_and_adverse(self):
        n = 8
        proof = {q: {k: np.ones(n, int) if k == 'masks' else np.zeros(n, int)
                     for k in a.PROOF} for q in ('prior', *h.QUESTIONS)}
        scores = {arm: {k: np.full(n, float(k == 'replay')) for k in a.METRICS}
                  for arm in h.INPUTS}
        scores['hybrid']['motion'][:] = .6
        scores['same_raw']['motion'][:] = np.arange(n)/20
        scores['same_transformer']['motion'][:] = .7
        rows = [(scores, proof)]
        row = a.summarize(rows, n)
        self.assertTrue(row['paired']['same_transformer']['motion']['adverse'])
        self.assertAlmostEqual(row['paired']['same_raw']['motion']['se'],
                               np.std(np.arange(n)/20, ddof=1)/np.sqrt(n))
        with self.assertRaises(ValueError):
            a.decision({split: row for split in h.FINAL})
        with patch.object(h, 'BATCHES', 1), patch.object(h, 'BATCH', n):
            result = a.decision(dict(familiar=row, regional=row))
            self.assertTrue(result['passed'])
            self.assertFalse(result['large_over_transformer_same_panel'])
            self.assertFalse(result['paths_over_primary'])
            scores['geometry']['motion'][:] = .6
            self.assertFalse(a.decision(dict(familiar=row, regional=a.summarize(rows, n)))['passed'])
        with self.assertRaises(ValueError):
            a.summarize(rows, n+1)
        scores['geometry']['links'][0] = np.nan
        with self.assertRaises(ValueError):
            a.summarize(rows, n)
        del scores['small']
        with self.assertRaises(ValueError):
            a.summarize(rows, n)

    def test_time_projection_and_guards(self):
        self.assertEqual(job.projection([1., 2.]), 393)
        for times in ([1.], [0, 2], [1, np.nan]):
            with self.assertRaises(ValueError):
                job.projection(times)
        for meter, error in [('elapsed_s', TimeoutError), ('host_peak_bytes', MemoryError),
                             ('cuda_reserved_peak_bytes', MemoryError)]:
            record = dict(elapsed_s=2, host_peak_bytes=1, cuda_reserved_peak_bytes=1)
            record[meter] = 10**12
            with patch.object(job, 'resources', return_value=record), self.assertRaises(error):
                job.check(0, Path('.'))


class Runner(unittest.TestCase):
    def setUp(self):
        root = Path('runs')
        if root.is_symlink():
            raise ValueError('Expected project runs directory')
        root.mkdir(exist_ok=True)
        self.out = Path(self.enterContext(TemporaryDirectory(dir=root)))/'output'
        self.enterContext(patch.object(job, 'OUT', self.out))
        self.enterContext(patch.object(job.limits, 'device', return_value=dict(numpy='2.3.5')))
        self.enterContext(patch.object(job, 'resources', return_value=dict(
            elapsed_s=1, host_peak_bytes=1, cuda_reserved_peak_bytes=1)))
        self.enterContext(patch.object(job.frozen, 'verify', side_effect=lambda n: dict(name=n)))
        self.enterContext(patch.object(job.frozen, 'load', side_effect=lambda n, d: n))
        self.enterContext(patch.object(job.frozen, 'parity', return_value={}))
        def neutral(model, context, device):
            return np.full((*context.shape[:3], 2), .5)
        self.enterContext(patch.object(job.frozen, 'infer', side_effect=neutral))
        # Final indices are remapped to practice data before any generation.
        self.enterContext(patch.dict(h.SEEDS, familiar=h.SEEDS['smoke'], regional=h.SEEDS['smoke_region']))
        self.enterContext(patch.object(h, 'BATCHES', 1))

    def launch(self):
        job.run(self.out, CODE, int(time.time()), job.TESTS)

    def test_mock_complete_and_no_duplicate(self):
        self.launch()
        result = json.loads((self.out/'summary.json').read_bytes())
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['smoke_data'], job.SIGNATURE)
        self.assertEqual(result['test']['regional']['worlds'], h.BATCH)
        self.assertEqual(set(result['test']['familiar']['counts']), set(h.INPUTS))
        self.assertFalse(result['decision']['passed'])
        self.assertLess((self.out/'summary.json').stat().st_size, job.limits.MAX_JSON)
        with self.assertRaises(ValueError):
            self.launch()

    def test_failed_preflight(self):
        with patch.object(job.frozen, 'verify', side_effect=ValueError('wrong file')):
            with self.assertRaises(ValueError):
                self.launch()
        record = json.loads((self.out/'partial.json').read_bytes())
        self.assertEqual(record['status'], 'stopped')
        self.assertEqual(record['stage'], 'exports')
        self.assertFalse(record['test'] or (self.out/'summary.json').exists())

    def test_over_time_rejects_before_test(self):
        with patch.object(job, 'projection', return_value=job.LIMIT), self.assertRaises(TimeoutError):
            self.launch()
        record = json.loads((self.out/'partial.json').read_bytes())
        self.assertEqual(record['stage'], 'smoke')
        self.assertFalse(record['test'] or (self.out/'summary.json').exists())

    def test_invalid_launch(self):
        now = time.time()
        for params in [(self.out, CODE, now, job.TESTS-1), (self.out, 'abc', now, job.TESTS),
                       (self.out, CODE, now-job.LIMIT, job.TESTS),
                       (self.out.parent, CODE, now, job.TESTS)]:
            with self.assertRaises((TimeoutError, ValueError)):
                job.validate(*params)
