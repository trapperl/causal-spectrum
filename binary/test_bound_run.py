"""Exercise the 006 run limits and recovery without a GPU or real alarms."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import bound_run as run


def read(out, name='summary.json'):
    return json.loads((out/name).read_text())


def sample(base, books, torch, verify, guard):
    guard()
    return dict(base=base, comparisons=books*10), dict(search=1.0)


class BoundRunTests(unittest.TestCase):
    def setUp(self):
        run.RUNS.mkdir(exist_ok=True)
        tmp = TemporaryDirectory(dir=run.RUNS)
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.cfg = run.settings('pilot')
        self.identity = dict(settings=self.cfg)
        self.enterContext(patch('bound_run.arm'))
        record = sample(self.cfg['smoke_base'], 4, None, True, lambda: None)[0]
        self.ref = self.enterContext(patch('bound_run.REFERENCE'))
        self.ref.read_text.return_value = json.dumps(dict(
            digest=run.fingerprint(record), comparisons=record['comparisons']))

    def prepare(self, path, start=None):
        path.mkdir(exist_ok=True)
        report = dict(identity=self.identity, status='ready', smoke_digest='test',
                      estimated_full_seconds=3, resources={})
        run.publish(path, 'smoke.json', report)
        run.checkpoint(path/'plan.gz', dict(start=start or run.clock(), smoke=report))

    def test_smoke_checks_reference_before_timing(self):
        with patch('bound_run.block', side_effect=sample) as job, \
             patch('bound_run.time.perf_counter', side_effect=[10, 12]):
            report = run.smoke(self.out, self.identity, None, run.clock())
        self.assertEqual(job.call_args_list[0].args[:4], (799800, 4, None, True))
        self.assertEqual(job.call_args_list[1].args[:4], (799400, 8, None, False))
        self.assertEqual(report['status'], 'ready')
        self.assertEqual(report['estimated_full_seconds'], run.estimate(2, 2))
        self.assertEqual((report['books_per_second'], report['parity_comparisons'],
                          report['cuda_cpu_comparisons']), (4, 40, 0))
        self.ref.read_text.return_value = json.dumps(dict(digest='wrong', comparisons=40))
        with patch('bound_run.block', side_effect=sample) as job, \
             self.assertRaisesRegex(AssertionError, 'CPU reference'):
            run.smoke(self.out, self.identity, None, run.clock())
        self.assertEqual(job.call_count, 1)

    def test_measured_refusal(self):
        gpu = Mock()
        cfg = run.settings('overnight')
        with patch('bound_run.block', side_effect=sample) as job, \
             patch('bound_run._resources', return_value={}), \
             patch('bound_run.time.perf_counter', side_effect=[10, 1010]), \
             self.assertRaisesRegex(TimeoutError, 'eight-hour'):
            run.smoke(self.out, dict(settings=cfg), gpu, run.clock())
        self.assertEqual(job.call_args_list[0].args[:4], (799800, 4, gpu, True))
        self.assertEqual(job.call_args_list[1].args[:4], (799900, cfg['books'], gpu, False))
        self.assertEqual(gpu.cuda.synchronize.call_count, 2)
        report = read(self.out, 'smoke.json')
        self.assertEqual(report['status'], 'too_long')
        self.assertEqual(report['cuda_cpu_comparisons'], 40)
        self.assertGreater(report['estimated_full_seconds'], run.LIMIT)
        with self.assertRaisesRegex(ValueError, 'clearance'):
            run.full(self.out, dict(settings=cfg), gpu)

    def test_stop_resume_integrity(self):
        def add(progress, result):
            progress['completed'] += 1
            progress['seeds'].append(result['base'])

        def stop_second(*args):
            if args[0] != self.cfg['base']:
                raise KeyboardInterrupt
            return sample(*args)

        self.enterContext(patch('bound_run.blank', lambda: dict(completed=0, seeds=[])))
        self.enterContext(patch('bound_run.accumulate', add))
        self.enterContext(patch('bound_run.summarize', dict))
        self.prepare(self.out)
        plan = run.restore(self.out/'plan.gz')
        with patch('bound_run.block', side_effect=stop_second), self.assertRaises(KeyboardInterrupt):
            run.full(self.out, self.identity, None)
        partial = read(self.out)
        self.assertEqual((partial['status'], partial['completed']), ('stopped', 1))
        self.assertFalse((self.out/'block-0001.gz').exists())
        first = self.out/'block-0000.gz'
        snapshot = first.read_bytes()
        with self.assertRaisesRegex(ValueError, 'resume'):
            run.full(self.out, self.identity, None)
        with self.assertRaisesRegex(ValueError, 'environment'):
            run.full(self.out, dict(self.identity, commit='different'), None, resume=True)
        with patch('bound_run.block', side_effect=sample) as job:
            run.full(self.out, self.identity, None, resume=True)
        self.assertEqual(job.call_count, 1)
        self.assertEqual(run.restore(self.out/'plan.gz'), plan)
        self.assertEqual(first.read_bytes(), snapshot)
        final = read(self.out)
        self.assertEqual((final['status'], final['completed']), ('complete', 2))
        self.assertEqual(final['seeds'], [799500, 799600])
        first.write_bytes(b'incomplete')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            run.full(self.out, self.identity, None, resume=True)

    def test_deadline_and_output_limits(self):
        self.assertEqual((run.LIMIT, run.WATCHDOG), (8*3600, 25*60))
        first = dict(wall=10., boot=20.)
        for now in (dict(wall=110., boot=21.), dict(wall=12., boot=120.)):
            with patch('bound_run.clock', return_value=now):
                self.assertEqual(run.remaining(first), run.LIMIT-100)
        origin = run.clock()
        origin['wall'] -= run.LIMIT-90
        self.prepare(self.out, origin)
        with patch('bound_run.block') as job, self.assertRaises(TimeoutError):
            run.full(self.out, self.identity, None, resume=True)
        job.assert_not_called()
        self.assertEqual(read(self.out)['status'], 'insufficient_time')
        cfg = run.settings('overnight')
        self.assertEqual((cfg['base'], cfg['stride']), (800000, 100))
        self.assertEqual((cfg['blocks'], cfg['books'], cfg['smoke_books']), (128, 256, 4))
        self.assertEqual((self.cfg['base'], self.cfg['blocks'], self.cfg['books']),
                         (799500, 2, 8))
        self.assertLess(cfg['blocks']*run.CHECKPOINT_SIZE, 19_000_000_000)
        payload = dict(x='a'*(run.PUBLIC//2))
        run.publish(self.out, 'smoke.json', payload)
        with self.assertRaisesRegex(ValueError, 'size limit'):
            run.publish(self.out, 'summary.json', payload)

    def test_checkpoint_must_follow_the_plan(self):
        self.prepare(self.out)
        plan = run.restore(self.out/'plan.gz')
        path = self.out/'block-0000.gz'
        payload = dict(index=0, plan=run.fingerprint(plan), resources={},
                       data=dict(base=self.cfg['base']+1))
        run.checkpoint(path, payload)
        with patch('bound_run.block') as job, self.assertRaisesRegex(ValueError, 'plan'):
            run.full(self.out, self.identity, None, resume=True)
        job.assert_not_called()
        path.rename(self.out/'block-0001.gz')
        with self.assertRaisesRegex(ValueError, 'sequence'):
            run.full(self.out, self.identity, None, resume=True)

    def test_cuda_rejects_unpinned_checkout(self):
        with patch('night_run.revision', return_value='a'*40), \
             self.assertRaisesRegex(ValueError, 'reviewed code commit'):
            run.environment(run.settings('overnight'), 'b'*40)


if __name__ == '__main__':
    unittest.main()
