"""Exercise the 008 run limits and recovery without a GPU or real alarms."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import row_run as run
import row_verify as replay


def read(out, name='summary.json'):
    return json.loads((out/name).read_text())


def sample(base, books, torch, verify, guard):
    guard()
    return dict(base=base, comparisons=books*28*501), dict(search=1.0)


class RowRunTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        run.RUNS.mkdir(exist_ok=True)
        tmp = TemporaryDirectory(dir=run.RUNS)
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.cfg = run.settings('pilot')
        self.identity = dict(settings=self.cfg)
        self.enterContext(patch('row_run.arm'))
        record = sample(self.cfg['smoke_base'], 4, None, True, lambda: None)[0]
        self.ref = self.enterContext(patch('row_run.REFERENCE'))
        self.ref.read_text.return_value = json.dumps(dict(
            digest=run.fingerprint(record), comparisons=record['comparisons']))

    def prepare(self, path, start=None):
        path.mkdir(exist_ok=True)
        ref = json.loads(self.ref.read_text())
        report = dict(identity=self.identity, status='ready', smoke_digest=ref['digest'],
                      parity_comparisons=ref['comparisons'], cuda_cpu_comparisons=0,
                      estimated_full_seconds=3, resources={})
        run.publish(path, 'smoke.json', report)
        run.checkpoint(path/'plan.gz', dict(start=start or run.clock(), smoke=report))

    def test_smoke_checks_reference_before_timing(self):
        with patch('row_run.block', side_effect=sample) as job, \
             patch('row_run.time.perf_counter', side_effect=[10, 12]):
            report = run.smoke(self.out, self.identity, None, run.clock())
        self.assertEqual(job.call_args_list[0].args[:4], (999800, 4, None, True))
        self.assertEqual(job.call_args_list[1].args[:4], (999400, 8, None, False))
        self.assertEqual(report['status'], 'ready')
        self.assertEqual(report['estimated_full_seconds'], run.estimate(2, 2))
        self.assertEqual((report['books_per_second'], report['parity_comparisons'],
                          report['cuda_cpu_comparisons']), (4, 56112, 0))
        self.ref.read_text.return_value = json.dumps(dict(digest='wrong', comparisons=56112))
        with patch('row_run.block', side_effect=sample) as job, \
             self.assertRaisesRegex(AssertionError, 'CPU reference'):
            run.smoke(self.out, self.identity, None, run.clock())
        self.assertEqual(job.call_count, 1)

    def test_measured_refusal(self):
        gpu = Mock()
        cfg = run.settings('overnight')
        with patch('row_run.block', side_effect=sample) as job, \
             patch('row_run._resources', return_value={}), \
             patch('row_run.time.perf_counter', side_effect=[10, 1010]), \
             self.assertRaisesRegex(TimeoutError, 'eight-hour'):
            run.smoke(self.out, dict(settings=cfg), gpu, run.clock())
        self.assertEqual(job.call_args_list[0].args[:4], (999800, 4, gpu, True))
        self.assertEqual(job.call_args_list[1].args[:4], (999900, cfg['books'], gpu, False))
        self.assertEqual(gpu.cuda.synchronize.call_count, 2)
        report = read(self.out, 'smoke.json')
        self.assertEqual(report['status'], 'too_long')
        self.assertEqual(report['cuda_cpu_comparisons'], 56112)
        self.assertGreater(report['estimated_full_seconds'], run.LIMIT)
        with self.assertRaisesRegex(ValueError, 'clearance'):
            run.full(self.out, dict(settings=cfg), gpu)

    def test_partial_reference_cannot_authorize_timing(self):
        pilot = dict(base=999800, comparisons=56111)
        self.ref.read_text.return_value = json.dumps(dict(
            digest=run.fingerprint(pilot), comparisons=pilot['comparisons']))
        with patch('row_run.block', return_value=(pilot, {})) as job, \
             self.assertRaisesRegex(AssertionError, 'CPU reference'):
            run.smoke(self.out, self.identity, None, run.clock())
        self.assertEqual(job.call_count, 1)
        self.assertFalse((self.out/'plan.gz').exists())

    def test_overnight_requires_gpu_and_complete_parity(self):
        identity = dict(settings=run.settings('overnight'))
        gpu = Mock()
        with patch('row_run.block') as job:
            with self.assertRaisesRegex(ValueError, 'device'):
                run.smoke(self.out, identity, None, run.clock())
            job.assert_not_called()
        with patch('row_run.block', side_effect=sample), \
             patch('row_run._resources', return_value={}), \
             patch('row_run.time.perf_counter', side_effect=[10, 12]):
            run.smoke(self.out, identity, gpu, run.clock())
        plan = run.restore(self.out/'plan.gz')
        plan['smoke']['cuda_cpu_comparisons'] = 0
        run.publish(self.out, 'smoke.json', plan['smoke'])
        run.checkpoint(self.out/'plan.gz', plan)
        with patch('row_run.block') as job, self.assertRaisesRegex(ValueError, 'parity'):
            run.full(self.out, identity, gpu)
        job.assert_not_called()

    def test_stop_resume_integrity(self):
        def add(progress, result):
            progress['completed'] += 1
            progress['seeds'].append(result['base'])

        def stop_second(*args):
            if args[0] != self.cfg['base']:
                raise KeyboardInterrupt
            return sample(*args)

        self.enterContext(patch('row_run.blank', lambda: dict(completed=0, seeds=[])))
        self.enterContext(patch('row_run.accumulate', add))
        self.enterContext(patch('row_run.summarize', dict))
        self.prepare(self.out)
        plan = run.restore(self.out/'plan.gz')
        with patch('row_run.block', side_effect=stop_second), self.assertRaises(KeyboardInterrupt):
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
        with patch('row_run.block', side_effect=sample) as job:
            run.full(self.out, self.identity, None, resume=True)
        self.assertEqual(job.call_count, 1)
        self.assertEqual(run.restore(self.out/'plan.gz'), plan)
        self.assertEqual(first.read_bytes(), snapshot)
        final = read(self.out)
        self.assertEqual((final['status'], final['completed']), ('complete', 2))
        self.assertEqual(final['seeds'], [999500, 999600])
        first.write_bytes(b'incomplete')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            run.full(self.out, self.identity, None, resume=True)

    def test_deadline_and_output_limits(self):
        self.assertEqual((run.LIMIT, run.WATCHDOG), (8*3600, 25*60))
        first = dict(wall=10., boot=20.)
        for now in (dict(wall=110., boot=21.), dict(wall=12., boot=120.)):
            with patch('row_run.clock', return_value=now):
                self.assertEqual(run.remaining(first), run.LIMIT-100)
        origin = run.clock()
        origin['wall'] -= run.LIMIT-90
        self.prepare(self.out, origin)
        with patch('row_run.block') as job, self.assertRaises(TimeoutError):
            run.full(self.out, self.identity, None, resume=True)
        job.assert_not_called()
        self.assertEqual(read(self.out)['status'], 'insufficient_time')
        cfg = run.settings('overnight')
        self.assertEqual((cfg['base'], cfg['stride']), (1_000_000, 100))
        self.assertEqual((cfg['blocks'], cfg['books'], cfg['smoke_books']), (128, 256, 4))
        self.assertEqual((self.cfg['base'], self.cfg['blocks'], self.cfg['books']),
                         (999500, 2, 8))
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
        with patch('row_run.block') as job, self.assertRaisesRegex(ValueError, 'plan'):
            run.full(self.out, self.identity, None, resume=True)
        job.assert_not_called()
        path.rename(self.out/'block-0001.gz')
        with self.assertRaisesRegex(ValueError, 'sequence'):
            run.full(self.out, self.identity, None, resume=True)

    def test_cuda_rejects_unpinned_checkout(self):
        with patch('night_run.revision', return_value='a'*40), \
             self.assertRaisesRegex(ValueError, 'reviewed code commit'):
            run.environment(run.settings('overnight'), 'b'*40)


def sample_replay(base, books):
    scores = [(base//100 + i) % books for i in range(len(replay.COLUMNS))]
    return dict(base=base, scores=scores), {}


def example(profile='pilot'):
    cfg = run.settings(profile)
    records = [sample_replay(cfg['base']+100*i, cfg['books'])[0]
               for i in range(cfg['blocks'])]
    hashes = [run.fingerprint(r) for r in records]
    totals = {}
    for i, column in enumerate(replay.COLUMNS):
        group, method, metric = column.split('/')
        row = totals.setdefault(group, {}).setdefault(method, {})
        row[metric] = sum(r['scores'][i] for r in records)
    return dict(status='complete', completed=cfg['blocks'], identity=dict(settings=cfg),
                block_digests=hashes, digest=run.fingerprint(hashes),
                score_columns=list(replay.COLUMNS), totals=totals,
                block_scores=[r['scores'] for r in records])


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.job = self.enterContext(patch('row_verify.block', side_effect=sample_replay))

    def test_replay_fixed_seeds_and_repeat_sample(self):
        replay.verify(example('overnight'), [3, 9])
        replay.verify(example(), [1])
        self.assertEqual(self.job.call_args_list,
                         [call(1_000_300, 256), call(1_000_900, 256), call(999600, 8)])
        self.job.reset_mock()
        s = example('overnight')
        indices = replay.verify(s, sample=5)
        self.assertEqual(len(set(indices)), 5)
        self.assertIn(' '.join(map(str, indices)), self.output.getvalue())
        replay.verify(s, indices)
        self.assertEqual(self.job.call_args_list[:5], self.job.call_args_list[5:])

    def test_reject_before_cpu_work(self):
        for args in (dict(), dict(indices=[0], sample=1), dict(indices=[1, 1]),
                     dict(indices=[-1]), dict(indices=[2]), dict(indices=[]),
                     dict(sample=0), dict(sample=3)):
            with self.assertRaises(ValueError):
                replay.verify(example(), **args)
        for change in (dict(status='partial'), dict(completed=1), dict(digest='a'*64),
                       dict(block_digests=['0'*64]*2), dict(block_scores=[[1], [1, 2]]),
                       dict(score_columns=[]), dict(totals={}), dict(identity={})):
            with self.assertRaises(ValueError):
                replay.verify(dict(example(), **change), [0])
        for field in ('study', 'books', 'blocks', 'base', 'stride', 'profile'):
            s = example()
            s['identity']['settings'][field] = 0
            with self.assertRaises(ValueError):
                replay.verify(s, [1])
        self.job.assert_not_called()

    def test_unsampled_scores_and_replay_mismatch(self):
        s = example()
        s['block_scores'][1][0] += 1
        with self.assertRaisesRegex(ValueError, 'Block sum'):
            replay.verify(s, [0])
        self.job.assert_not_called()
        group, method, metric = s['score_columns'][0].split('/')
        s['totals'][group][method][metric] += 1
        with self.assertRaisesRegex(ValueError, 'score mismatch'):
            replay.verify(s, [1])
        s = example()
        s['block_digests'].reverse()
        s['digest'] = run.fingerprint(s['block_digests'])
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            replay.verify(s, [1])

    def test_invalid_input_files(self):
        for body in [b'{"completed":0,"completed":2}', b' '*2**20]:
            path = Mock()
            path.open.return_value = BytesIO(body)
            with self.assertRaises(ValueError):
                replay._read(path)


if __name__ == '__main__':
    unittest.main()
