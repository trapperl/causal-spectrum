"""Exercise the overnight limits and deterministic checkpoint recovery for 004."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from opinion_experiment import block, fingerprint
import opinion_run as run


def read(folder, name='summary.json'):
    return json.loads((folder/name).read_text())


class TestOpinionRun(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(run.settings('pilot'), episodes_per_seed=120)
        self.identity = dict(settings=self.cfg)
        # Exercise watchdog scheduling without sending real alarms to unittest.
        timer = patch('opinion_run.arm')
        timer.start()
        self.addCleanup(timer.stop)

    def prepare(self, folder, start=None):
        folder.mkdir()
        report = dict(identity=self.identity, status='ready', smoke_digest='test',
                      estimated_full_seconds=3, resources={})
        run.publish(folder, 'smoke.json', report)
        run.checkpoint(folder/'plan.gz', dict(start=start or run.clock(), smoke=report))

    def test_stop_resume_and_identity(self):
        direct, paused = self.root/'direct', self.root/'paused'
        self.prepare(direct)
        self.prepare(paused)
        run.full(direct, self.identity, None)
        plan = run.restore(paused/'plan.gz')
        def stop_second(*args):
            if args[0] != self.cfg['base']:
                raise KeyboardInterrupt
            return block(*args)
        with patch('opinion_run.block', side_effect=stop_second), self.assertRaises(KeyboardInterrupt):
            run.full(paused, self.identity, None)
        partial = read(paused)
        self.assertEqual((partial['status'], partial['completed']), ('stopped', 1))
        self.assertTrue(partial['rates']['standard'])
        self.assertFalse((paused/'block-0001.gz').exists())
        snapshot = (paused/'block-0000.gz').read_bytes()
        with self.assertRaisesRegex(ValueError, 'resume'):
            run.full(paused, self.identity, None)
        with self.assertRaisesRegex(ValueError, 'environment'):
            run.full(paused, dict(self.identity, commit='different'), None, resume=True)
        run.full(paused, self.identity, None, resume=True)
        self.assertEqual(run.restore(paused/'plan.gz'), plan)
        self.assertEqual(snapshot, (paused/'block-0000.gz').read_bytes())
        original, resumed = read(direct), read(paused)
        self.assertEqual((resumed['status'], resumed['completed']), ('complete', 2))
        for k in run.summarize(run.blank()):
            self.assertEqual(original[k], resumed[k])
        self.assertLess(sum(p.stat().st_size for p in paused.glob('*.json')) +
                        run.REPORT_SPACE, run.PUBLIC)
        (paused/'block-0000.gz').write_bytes(b'incomplete')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            run.full(paused, self.identity, None, resume=True)

    def test_measured_smoke_refusal(self):
        record = dict(signatures={str(i): str(i+1) for i in range(6)})
        reference = dict(digest=fingerprint(record), search=record['signatures'])
        with patch('opinion_run.block', return_value=(record, {})) as job, \
             patch('opinion_run.REFERENCE') as ref, \
             patch('opinion_run.time.perf_counter', side_effect=[10, 20010]):
            ref.read_text.return_value = json.dumps(reference)
            with self.assertRaisesRegex(TimeoutError, 'nine-hour'):
                run.smoke(self.root, self.identity, None, run.clock())
            self.assertEqual(job.call_count, 2)
            self.assertEqual(job.call_args_list[0].args[:4], (499800, 120, run.SMALL, 'full'))
            self.assertEqual(job.call_args_list[1].args[:4], (499400, 120, run.FULL, 'tiny'))
        report = read(self.root, 'smoke.json')
        self.assertEqual(report['status'], 'too_long')
        self.assertEqual(report['parity_prefixes'], 5760)
        self.assertGreater(report['estimated_full_seconds'], run.LIMIT)
        with patch('opinion_run.block') as job, self.assertRaisesRegex(ValueError, 'clearance'):
            run.full(self.root, self.identity, None)
        job.assert_not_called()

    def test_deadline_covers_smoke_and_restarts(self):
        self.assertEqual(run.LIMIT, 9*3600)
        self.assertEqual(run.WATCHDOG, 25*60)
        self.assertEqual(run.estimate(10, 640), 7680)
        for v in (0, -1, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                run.estimate(v, 640)
        first = dict(wall=10., boot=20.)
        for now in (dict(wall=110., boot=21.), dict(wall=12., boot=120.)):
            with patch('opinion_run.clock', return_value=now):
                self.assertEqual(run.remaining(first), run.LIMIT-100)
        late = self.root/'late'
        start = run.clock()
        start['wall'] -= run.LIMIT-90
        self.prepare(late, start)
        with patch('opinion_run.block') as job, self.assertRaises(TimeoutError):
            run.full(late, self.identity, None, resume=True)
        job.assert_not_called()
        self.assertEqual(read(late)['status'], 'insufficient_time')

    def test_workload_and_combined_size_bound(self):
        cfg = run.settings('overnight')
        self.assertEqual((cfg['base'], cfg['timing_base']), (500000, 499900))
        self.assertEqual(cfg['episodes_per_seed']*sum(cfg['layout'])*cfg['blocks'], 471859200)
        self.assertLess(cfg['blocks']*run.CHECKPOINT_SIZE, 20_000_000_000)
        payload = dict(x='a'*(run.PUBLIC//2))
        run.publish(self.root, 'smoke.json', payload)
        with self.assertRaisesRegex(ValueError, 'size limit'):
            run.publish(self.root, 'summary.json', payload)
        self.assertFalse((self.root/'summary.json').exists())


if __name__ == '__main__':
    unittest.main()
