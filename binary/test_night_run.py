"""Check interrupted recovery, fixed duration and an independent test panel."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from night_experiment import block, SMALL, fingerprint
from night_run import (LIMIT, WATCHDOG, PUBLIC, budget, settings, estimate, full, smoke,
                       bounded_write, checkpoint, restore, REFERENCE, arm)


def read(path):
    return json.loads(path.read_text())


class TestNightRun(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(settings('pilot'), episodes_per_seed=60)
        self.identity = dict(settings=self.cfg)
        self.mono = time.clock_gettime(time.CLOCK_BOOTTIME)
        # Do not arm real process timers in the test runner.
        mock = patch('night_run.arm')
        self.armed = mock.start()
        self.addCleanup(mock.stop)

    def prepare(self, path, start=None):
        path.mkdir()
        report = dict(status='ready', identity=self.identity, estimated_full_seconds=3,
                      smoke_digest='test', resources={})
        bounded_write(path/'smoke.json', report)
        checkpoint(path/'plan.gz', dict(start=time.time() if start is None else start, smoke=report))

    def test_interrupted_replay_is_identical(self):
        direct, paused = self.root/'direct', self.root/'paused'
        self.prepare(direct)
        self.prepare(paused)
        full(direct, self.identity, None, self.mono)
        old = restore(paused/'plan.gz')
        def stop_second(*args, **kw):
            if args[0] != self.cfg['base']:
                raise KeyboardInterrupt
            return block(*args, **kw)
        with patch('night_run.block', side_effect=stop_second), self.assertRaises(KeyboardInterrupt):
            full(paused, self.identity, None, self.mono)
        partial = read(paused/'summary.json')
        self.assertEqual((partial['status'], partial['completed']), ('stopped', 1))
        self.assertEqual(partial['totals']['standard']['adaptive']['n'], 4*60)
        self.assertFalse((paused/'block-0001.gz').exists())
        cp = (paused/'block-0000.gz').read_bytes()
        with self.assertRaisesRegex(ValueError, 'resume'):
            full(paused, self.identity, None, self.mono)
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            full(paused, dict(self.identity, changed=True), None, self.mono, True)
        full(paused, self.identity, None, self.mono, True)
        self.assertEqual(cp, (paused/'block-0000.gz').read_bytes())
        self.assertEqual(restore(paused/'plan.gz'), old)
        completed = read(paused/'summary.json')
        self.assertEqual(completed['status'], 'complete')
        self.assertEqual(completed['completed'], 2)
        reference = read(direct/'summary.json')
        for key in ('totals', 'rates', 'choices', 'digest', 'paired'):
            self.assertEqual(completed[key], reference[key])
        self.assertLess((paused/'summary.json').stat().st_size, PUBLIC)
        (paused/'block-0000.gz').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            full(paused, self.identity, None, self.mono, True)

    def test_measured_smoke_refusal_and_reserved_seeds(self):
        tiny, _ = block(299200, 45, SMALL, 'tiny')
        ref = dict(digest=fingerprint(tiny), search=tiny['signatures'])
        with patch('night_run.block', return_value=(tiny, {})), \
             patch('night_run.REFERENCE') as path, \
             patch('night_run.time.perf_counter', side_effect=[0, 20000]), \
             self.assertRaisesRegex(TimeoutError, 'exceeds'):
            path.read_text.return_value = json.dumps(ref)
            smoke(self.root, self.identity, None, time.time(), self.mono)
        report = read(self.root/'smoke.json')
        self.assertEqual(report['status'], 'too_long')
        self.assertGreater(report['estimated_full_seconds'], LIMIT)
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            full(self.root, self.identity, None, self.mono)
        self.assertEqual(settings('overnight')['base'], 400000)
        self.assertLess(self.cfg['base']+self.cfg['blocks']*100, 400000)
        self.assertEqual(read(REFERENCE)['episodes_per_seed'], 120)

    def test_deadline_and_progress_watchdog(self):
        self.assertEqual(LIMIT, 28800)
        self.assertLess(WATCHDOG, 1800)
        with patch('night_run.signal.setitimer') as timer:
            arm(LIMIT)
            self.assertEqual(timer.call_args.args[1], WATCHDOG)
            arm(101)
            self.assertEqual(timer.call_args.args[1], 101)
            with self.assertRaises(TimeoutError):
                arm(0)
        self.assertLessEqual(budget(time.time()-100, self.mono), LIMIT-100)
        self.assertLessEqual(budget(time.time(), self.mono-50), LIMIT-50)
        self.assertEqual(estimate(10, 2), 25)
        with self.assertRaises(ValueError):
            estimate(float('nan'), 1)
        folder = self.root/'late'
        self.prepare(folder, start=time.time()-LIMIT+90)
        with patch('night_run.block') as job, self.assertRaises(TimeoutError):
            full(folder, self.identity, None, self.mono, resume=True)
        job.assert_not_called()
        self.assertEqual(read(folder/'summary.json')['status'], 'insufficient_time')

    def test_summary_cap(self):
        with self.assertRaisesRegex(ValueError, 'size limit'):
            bounded_write(self.root/'bad.json', dict(data='a'*PUBLIC))
        self.assertFalse((self.root/'bad.json').exists())


if __name__ == '__main__':
    unittest.main()
