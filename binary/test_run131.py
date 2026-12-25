"""131. Test the guarded runner with practice data and no neural exports."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import numpy as np

import run131 as job
from test_bridge131 import Vote


CODE = 'a'*40


class Bounds(unittest.TestCase):
    def test_projection(self):
        self.assertEqual(job.projection(dict(smoke=.125, stress=.25)), 393)
        for times in ({}, dict(smoke=1, stress=np.inf), dict(smoke=0, stress=1)):
            with self.assertRaises(ValueError):
                job.projection(times)

    def test_limits(self):
        for key, error in [('elapsed_s', TimeoutError), ('host_peak_bytes', MemoryError),
                           ('cuda_reserved_peak_bytes', MemoryError)]:
            record = dict(elapsed_s=1, host_peak_bytes=1, cuda_reserved_peak_bytes=1)
            record[key] = 10**12
            with patch.object(job, 'resources', return_value=record), self.assertRaises(error):
                job.check(0, Path('.'))
        with patch.object(job, 'resources', return_value=dict(elapsed_s=1, host_peak_bytes=1,
                                                              cuda_reserved_peak_bytes=1)):
            with patch.object(job.shutil, 'disk_usage') as disk, self.assertRaises(OSError):
                disk.return_value.free = 3
                job.check(0, Path('.'))


class Runner(unittest.TestCase):
    def setUp(self):
        root = Path('runs')
        if root.is_symlink():
            raise ValueError('Expected project-local directory')
        root.mkdir(exist_ok=True)
        self.out = Path(self.enterContext(TemporaryDirectory(dir=root)))/'output'
        self.enterContext(patch.object(job, 'OUT', self.out))
        self.enterContext(patch.object(job.limits, 'device', return_value=dict(numpy='2.3.5')))
        self.enterContext(patch.object(job, 'resources', return_value=dict(
            elapsed_s=1, host_peak_bytes=1, cuda_reserved_peak_bytes=1)))
        self.enterContext(patch.object(job.frozen, 'verify', side_effect=lambda n: dict(name=n)))
        self.enterContext(patch.object(job.frozen, 'Predict', return_value=Vote()))
        self.enterContext(patch.object(job.frozen, 'parity', return_value={}))
        # Exercise the entire control flow with BOTH worlds and menus on practice streams.
        for mapping in (job.bridge.ROOTS, job.bridge.MENU_BASE):
            self.enterContext(patch.dict(mapping, familiar=mapping['smoke'], transfer=mapping['stress']))
        self.enterContext(patch.object(job.audit, 'BATCHES', 4))

    def launch(self):
        job.run(self.out, CODE, int(time.time()), job.TESTS)

    def test_complete_and_no_duplicate(self):
        self.launch()
        result = json.loads((self.out/'summary.json').read_bytes())
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['smoke_data'], job.SIGNATURE)
        self.assertEqual(result['test']['transfer']['worlds'], 128)
        self.assertEqual(set(result['test']['familiar']['totals']), set(job.audit.ARMS))
        self.assertFalse(result['decision']['passed'])
        self.assertLess((self.out/'summary.json').stat().st_size, job.limits.MAX_JSON)
        with self.assertRaises(ValueError):
            self.launch()

    def test_bad_identity(self):
        now = int(time.time())
        for params in [(self.out, CODE, now, job.TESTS-1), (self.out, 'abc', now, job.TESTS),
                       (self.out, CODE, now-job.LIMIT, job.TESTS), (self.out.parent, CODE, now, job.TESTS)]:
            with self.assertRaises((ValueError, TimeoutError)):
                job.validate(*params)
        with patch.object(job.frozen, 'verify', side_effect=ValueError('wrong export')):
            with self.assertRaises(ValueError):
                self.launch()
        record = json.loads((self.out/'partial.json').read_bytes())
        self.assertEqual(record['stage'], 'exports')
        self.assertFalse(record['test'] or (self.out/'summary.json').exists())

    def test_preflight_mismatch(self):
        with patch.object(job, 'SIGNATURE', 'changed'), self.assertRaises(ValueError):
            self.launch()
        record = json.loads((self.out/'partial.json').read_bytes())
        self.assertEqual(record['status'], 'stopped')
        self.assertFalse(record['test'] or (self.out/'summary.json').exists())

    def test_over_time_prevents_evaluation(self):
        with patch.object(job, 'projection', return_value=job.LIMIT), self.assertRaises(TimeoutError):
            self.launch()
        record = json.loads((self.out/'partial.json').read_bytes())
        self.assertEqual(record['stage'], 'smoke')
        self.assertFalse(record['test'] or (self.out/'summary.json').exists())
