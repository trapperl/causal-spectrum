"""Exercise the 011 run limits and recovery without a GPU or real alarms."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import bridge_run as run
import bridge_verify as replay


def read(out, name='summary.json'):
    return json.loads((out/name).read_text())


def record(base, machines, steps):
    core = dict(signatures=dict(example=base), totals={}, scores=[])
    neural = dict(info={}, totals={}, scores=[])
    scores = []
    for i, column in enumerate(replay.COLUMNS):
        group, arm = column.split('/')
        part = core if column in replay.CORE_COLUMNS else neural
        value = 40 + (base//100 + i) % 100
        part['totals'].setdefault(group, {})[arm] = dict(correct=value, n=200)
        part['scores'].append(value)
        scores.append(value)
    return dict(base=base, per_condition=machines, steps=steps, core=core, neural=neural,
                comparisons=machines*run.COMPARISONS, scores=scores, model=dict(weights=[base]))


def phases():
    return dict(fit_d1=0.5, fit_d2=0.25, fit_d3=0.125, inference_d1=0.25, jepa=0.5)


def sample(base, machines, steps, torch, verify, guard, *, export=None):
    guard()
    if export is not None:
        export.write_bytes(b'local weights')
    return record(base, machines, steps), phases()


class BridgeRunTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        run.RUNS.mkdir(exist_ok=True)
        tmp = TemporaryDirectory(dir=run.RUNS)
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.cfg = run.settings('pilot')
        self.identity = dict(settings=self.cfg)
        self.enterContext(patch('bridge_run.arm'))
        smoke = record(self.cfg['smoke_base'], 4, 4)
        self.ref = self.enterContext(patch('bridge_run.REFERENCE'))
        self.ref.read_text.return_value = json.dumps(dict(
            digest=run.fingerprint(smoke['core']), comparisons=smoke['comparisons']))

    def prepare(self, path, start=None):
        path.mkdir(exist_ok=True)
        ref = json.loads(self.ref.read_text())
        report = dict(identity=self.identity, status='ready', smoke_digest=ref['digest'],
                      parity_comparisons=ref['comparisons'], cuda_cpu_comparisons=0,
                      phase_seconds=phases(),
                      estimated_full_seconds=3, resources={})
        run.publish(path, 'smoke.json', report)
        run.checkpoint(path/'plan.gz', dict(start=start or run.clock(), smoke=report))

    def test_smoke_checks_reference_before_timing(self):
        def observe(*args):
            status = read(self.out, 'live.json')
            self.assertEqual(status['status'], 'checking' if args[4] else 'timing')
            self.assertEqual((status['phase'], status['completed']), ('smoke', 0))
            self.assertEqual(status['totals'], {})
            return sample(*args)

        with patch('bridge_run.block', side_effect=observe) as job, \
             patch('bridge_run.time.perf_counter', side_effect=[10, 12]):
            report = run.smoke(self.out, self.identity, None, run.clock())
        self.assertEqual(job.call_args_list[0].args[:5], (1299800, 4, 4, None, True))
        self.assertEqual(job.call_args_list[1].args[:5], (1299400, 4, 4, None, False))
        self.assertEqual(report['status'], 'ready')
        self.assertEqual(report['estimated_full_seconds'], run.estimate(2, 2))
        self.assertEqual((report['machines_per_second'], report['parity_comparisons'],
                          report['cuda_cpu_comparisons']), (2, 4*run.COMPARISONS, 0))
        status = read(self.out, 'live.json')
        self.assertEqual((status['status'], status['machines_per_second']), ('ready', 2))
        self.assertEqual(status['estimated_full_seconds'], report['estimated_full_seconds'])
        self.assertFalse((self.out/'model.json').exists())
        self.assertFalse((self.out/'attachment.npz').exists())
        self.ref.read_text.return_value = json.dumps(dict(digest='wrong', comparisons=4*run.COMPARISONS))
        with patch('bridge_run.block', side_effect=sample) as job, \
             self.assertRaisesRegex(AssertionError, 'CPU reference'):
            run.smoke(self.out, self.identity, None, run.clock())
        self.assertEqual(job.call_count, 1)
        self.assertEqual(read(self.out, 'live.json')['status'], 'failed')

    def test_measured_refusal(self):
        gpu = Mock()
        cfg = run.settings('overnight')
        with patch('bridge_run.block', side_effect=sample) as job, \
             patch('bridge_run._resources', return_value={}), \
             patch('bridge_run.time.perf_counter', side_effect=[10, 3010]), \
             self.assertRaisesRegex(TimeoutError, 'eight-hour'):
            run.smoke(self.out, dict(settings=cfg), gpu, run.clock())
        self.assertEqual(job.call_args_list[0].args[:5], (1299800, 4, 4, gpu, True))
        self.assertEqual(job.call_args_list[1].args[:5], (1299900, cfg['machines'], 320, gpu, False))
        self.assertEqual(gpu.cuda.synchronize.call_count, 2)
        report = read(self.out, 'smoke.json')
        self.assertEqual(report['status'], 'too_long')
        self.assertEqual(report['cuda_cpu_comparisons'], 4*run.COMPARISONS)
        self.assertGreater(report['estimated_full_seconds'], run.LIMIT)
        self.assertEqual(read(self.out, 'live.json')['status'], 'too_long')
        with self.assertRaisesRegex(ValueError, 'clearance'):
            run.full(self.out, dict(settings=cfg), gpu)

    def test_partial_reference_cannot_authorize_timing(self):
        pilot = record(1299800, 4, 4)
        pilot['comparisons'] -= 1
        self.ref.read_text.return_value = json.dumps(dict(
            digest=run.fingerprint(pilot['core']), comparisons=pilot['comparisons']))
        with patch('bridge_run.block', return_value=(pilot, {})) as job, \
             self.assertRaisesRegex(AssertionError, 'CPU reference'):
            run.smoke(self.out, self.identity, None, run.clock())
        self.assertEqual(job.call_count, 1)
        self.assertFalse((self.out/'plan.gz').exists())

    def test_overnight_requires_gpu_and_complete_parity(self):
        identity = dict(settings=run.settings('overnight'))
        gpu = Mock()
        with patch('bridge_run.block') as job:
            with self.assertRaisesRegex(ValueError, 'device'):
                run.smoke(self.out, identity, None, run.clock())
            job.assert_not_called()
        with patch('bridge_run.block', side_effect=sample), \
             patch('bridge_run._resources', return_value={}), \
             patch('bridge_run.time.perf_counter', side_effect=[10, 12]):
            run.smoke(self.out, identity, gpu, run.clock())
        plan = run.restore(self.out/'plan.gz')
        plan['smoke']['cuda_cpu_comparisons'] = 0
        run.publish(self.out, 'smoke.json', plan['smoke'])
        run.checkpoint(self.out/'plan.gz', plan)
        with patch('bridge_run.block') as job, self.assertRaisesRegex(ValueError, 'parity'):
            run.full(self.out, identity, gpu)
        job.assert_not_called()

    def test_stop_resume_integrity(self):
        def add(progress, result):
            progress['completed'] += 1
            progress['seeds'].append(result['base'])
            progress['totals'] = dict(test=dict(local=dict(n=4*progress['completed'])))

        def stop_second(*args, **kwargs):
            if args[0] == self.cfg['base']:
                self.assertEqual(kwargs, dict(export=self.out/'attachment.npz'))
            else:
                self.assertEqual(kwargs, {})
                snapshot = read(self.out, 'live.json')
                self.assertEqual((snapshot['status'], snapshot['completed']), ('running', 1))
                self.assertEqual(snapshot['totals']['test']['local']['n'], 4)
                raise KeyboardInterrupt
            return sample(*args, **kwargs)

        self.enterContext(patch('bridge_run.blank', lambda: dict(completed=0, seeds=[])))
        self.enterContext(patch('bridge_run.accumulate', add))
        self.enterContext(patch('bridge_run.summarize', dict))
        self.prepare(self.out)
        plan = run.restore(self.out/'plan.gz')
        with patch('bridge_run.block', side_effect=stop_second), self.assertRaises(KeyboardInterrupt):
            run.full(self.out, self.identity, None)
        partial = read(self.out)
        self.assertEqual((partial['status'], partial['completed']), ('stopped', 1))
        self.assertEqual(read(self.out, 'live.json')['status'], 'stopped')
        self.assertFalse((self.out/'block-0001.gz').exists())
        model = read(self.out, 'model.json')
        self.assertEqual(model, dict(weights=[1299500]))
        self.assertEqual(partial['model_digest'], run.fingerprint(model))
        self.assertEqual(partial['timing']['phase_seconds']['fit_d1'], 0.5)
        first = self.out/'block-0000.gz'
        snapshot = first.read_bytes()
        with self.assertRaisesRegex(ValueError, 'resume'):
            run.full(self.out, self.identity, None)
        with self.assertRaisesRegex(ValueError, 'environment'):
            run.full(self.out, dict(self.identity, commit='different'), None, resume=True)
        export = self.out/'attachment.npz'
        weights = export.read_bytes()
        self.assertEqual(weights, b'local weights')
        self.assertNotIn('attachment', json.dumps(partial))
        export.unlink()
        with self.assertRaisesRegex(ValueError, 'attachment'):
            run.full(self.out, self.identity, None, resume=True)
        export.write_bytes(b'altered')
        with self.assertRaisesRegex(ValueError, 'attachment'):
            run.full(self.out, self.identity, None, resume=True)
        export.write_bytes(weights)
        # Reject an altered export. If a crash prevented the original export,
        # restore it from the completed checkpoint without rerunning block zero.
        run.write(self.out/'model.json', dict(weights=[1]))
        with self.assertRaisesRegex(ValueError, 'Saved model'):
            run.full(self.out, self.identity, None, resume=True)
        (self.out/'model.json').unlink()
        with patch('bridge_run.block', side_effect=sample) as job:
            run.full(self.out, self.identity, None, resume=True)
        self.assertEqual(job.call_count, 1)
        self.assertEqual(job.call_args.kwargs, {})
        self.assertEqual(export.read_bytes(), weights)
        self.assertEqual(run.restore(self.out/'plan.gz'), plan)
        self.assertEqual(first.read_bytes(), snapshot)
        final = read(self.out)
        self.assertEqual((final['status'], final['completed']), ('complete', 2))
        self.assertEqual(final['seeds'], [1299500, 1299600])
        self.assertEqual(read(self.out, 'model.json'), model)
        self.assertEqual(final['model_digest'], partial['model_digest'])
        timing = final['timing']
        self.assertEqual(timing['phase_seconds']['fit_d1'], 1)
        self.assertEqual((timing['model_fits'], timing['fit_seconds'],
                          timing['inference_seconds']), (120, 1.75, 0.5))
        self.assertEqual(timing['machines'], 8)
        self.assertEqual(timing['jepa_models'], 2)
        self.assertEqual(timing['jepa_steps'], 8)
        self.assertEqual(timing['jepa_seconds_per_step'], 1/8)
        self.assertEqual(final['block_denominators'], [[200]*len(replay.COLUMNS)]*2)
        self.assertEqual(timing['block_wall_seconds'][0], partial['timing']['compute_seconds'])
        self.assertEqual(len(timing['block_phase_seconds']), 2)
        snapshot = read(self.out, 'live.json')
        self.assertEqual((snapshot['status'], snapshot['completed']), ('complete', 2))
        self.assertEqual(snapshot['totals'], final['totals'])
        self.assertEqual(snapshot['totals']['test']['local']['n'], 8)
        self.assertEqual(snapshot['timing']['phase_seconds'], timing['phase_seconds'])
        self.assertNotIn('block_phase_seconds', snapshot['timing'])
        self.assertNotIn('model', snapshot)
        self.assertNotIn('seeds', snapshot)
        first.write_bytes(b'incomplete')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            run.full(self.out, self.identity, None, resume=True)

    def test_training_time_and_throughput(self):
        a = run.timing_sample(dict(fit_d1=1, planning=0.25), 2, 0.9)
        b = run.timing_sample(dict(fit_d1=2, planning=0.5), 3, 1.5)
        t = run.timing_summary([a, b], 8, 10, 4)
        self.assertEqual(t['phase_seconds'], dict(fit_d1=3, planning=0.75))
        self.assertEqual(t['phase_seconds_per_block']['fit_d1'], 1.5)
        self.assertEqual(t['phase_seconds_per_machine']['fit_d1'], 3/16)
        self.assertEqual(t['block_phase_seconds'], [a['phase_seconds'], b['phase_seconds']])
        self.assertEqual(t['block_cpu_seconds'], [0.9, 1.5])
        self.assertEqual((t['compute_seconds'], t['process_cpu_seconds']), (5, 2.4))
        self.assertEqual((t['machines_per_second'], t['elapsed_machines_per_second']), (3.2, 1.6))
        self.assertIsNone(run.timing_summary([], 8, 0, 4)['machines_per_second'])
        for value in (-0.1, float('inf'), float('nan')):
            with self.assertRaisesRegex(ValueError, 'timing'):
                run.timing_sample(dict(fit_d1=value), 1, 1)

    def test_output_budget_includes_trained_model(self):
        payload = dict(weights='a'*(run.PUBLIC//3))
        run.publish(self.out, 'smoke.json', payload)
        run.export_model(self.out, payload)
        with self.assertRaisesRegex(ValueError, 'size limit'):
            run.publish(self.out, 'summary.json', payload)

    def test_model_roundtrip_with_standalone_reader(self):
        import numpy as np
        from world_model import dumps, fit, load, predict

        x = np.arange(256).reshape(1, 4, 64)
        model = fit(x, (x & 15) ^ (x >> 4))
        data = json.loads(dumps(model))
        self.assertEqual(run.export_model(self.out, data), run.fingerprint(data))
        trained = load(self.out/'model.json')
        queries = np.broadcast_to(np.arange(256), (1, 4, 256))
        np.testing.assert_array_equal(predict(trained, queries), predict(model, queries))

    def test_reject_missing_weights_before_checkpoint(self):
        self.prepare(self.out)
        data, times = sample(self.cfg['base'], 4, 4, None, False, lambda: None)
        del data['model']
        with patch('bridge_run.block', return_value=(data, times)), \
             self.assertRaisesRegex(ValueError, 'Missing trained model'):
            run.full(self.out, self.identity, None)
        self.assertFalse((self.out/'block-0000.gz').exists())
        self.assertEqual(read(self.out)['completed'], 0)

    def test_deadline_and_output_limits(self):
        self.assertEqual((run.LIMIT, run.WATCHDOG), (8*3600, 25*60))
        first = dict(wall=10., boot=20.)
        for now in (dict(wall=110., boot=21.), dict(wall=12., boot=120.)):
            with patch('bridge_run.clock', return_value=now):
                self.assertEqual(run.remaining(first), run.LIMIT-100)
        origin = run.clock()
        origin['wall'] -= run.LIMIT-90
        self.prepare(self.out, origin)
        with patch('bridge_run.block') as job, self.assertRaises(TimeoutError):
            run.full(self.out, self.identity, None, resume=True)
        job.assert_not_called()
        self.assertEqual(read(self.out)['status'], 'insufficient_time')
        self.assertEqual(read(self.out, 'live.json')['status'], 'insufficient_time')
        cfg = run.settings('overnight')
        self.assertEqual((cfg['base'], cfg['stride']), (1_300_000, 100))
        self.assertEqual((cfg['blocks'], cfg['machines'], cfg['smoke_machines']), (16, 64, 4))
        self.assertEqual((cfg['steps'], cfg['smoke_steps'], cfg['jepa_device']), (320, 4, 'cpu'))
        self.assertEqual((self.cfg['base'], self.cfg['blocks'], self.cfg['machines']),
                         (1299500, 2, 4))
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
        with patch('bridge_run.block') as job, self.assertRaisesRegex(ValueError, 'plan'):
            run.full(self.out, self.identity, None, resume=True)
        job.assert_not_called()
        path.rename(self.out/'block-0001.gz')
        with self.assertRaisesRegex(ValueError, 'sequence'):
            run.full(self.out, self.identity, None, resume=True)

    def test_failure_leaves_only_screened_metrics_in_live_file(self):
        self.prepare(self.out)
        with patch('bridge_run.block', side_effect=RuntimeError('private detail')), \
             self.assertRaises(RuntimeError):
            run.full(self.out, self.identity, None)
        status = read(self.out, 'live.json')
        self.assertEqual((status['phase'], status['status'], status['completed']),
                         ('full', 'failed', 0))
        self.assertNotIn('private detail', json.dumps(status))
        self.assertNotIn('identity', status)

    def test_cuda_rejects_unpinned_checkout(self):
        with patch('night_run.revision', return_value='a'*40), \
             self.assertRaisesRegex(ValueError, 'reviewed code commit'):
            run.environment(run.settings('overnight'), 'b'*40)


def sample_replay(base, machines, steps):
    return record(base, machines, steps), phases()


def example():
    cfg = run.settings('pilot')
    records = [record(cfg['base']+100*i, cfg['machines'], cfg['steps'])
               for i in range(cfg['blocks'])]
    hashes = [run.fingerprint(r['core']) for r in records]
    totals = {}
    for i, column in enumerate(replay.COLUMNS):
        group, method = column.split('/')
        totals.setdefault(group, {})[method] = dict(
            correct=sum(r['scores'][i] for r in records), n=200*len(records))
    return dict(status='complete', completed=cfg['blocks'], identity=dict(settings=cfg),
                block_digests=hashes, digest=run.fingerprint(hashes),
                model_digest=run.fingerprint(records[0]['model']),
                score_columns=list(replay.COLUMNS), totals=totals,
                block_scores=[r['scores'] for r in records],
                block_denominators=[replay.denominators(r) for r in records])


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.job = self.enterContext(patch('bridge_verify.block', side_effect=sample_replay))

    def test_replay_fixed_seeds_and_repeat_sample(self):
        replay.verify(example(), [1])
        self.assertEqual(self.job.call_args_list,
                         [call(1299600, 4, 4)])
        self.job.reset_mock()
        s = example()
        indices = replay.verify(s, sample=2)
        self.assertEqual(len(set(indices)), 2)
        self.assertIn(' '.join(map(str, indices)), self.output.getvalue())
        replay.verify(s, indices)
        self.assertEqual(self.job.call_args_list[:2], self.job.call_args_list[2:])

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
        for field in ('study', 'steps', 'machines', 'blocks', 'base', 'stride', 'profile'):
            s = example()
            s['identity']['settings'][field] = 0
            with self.assertRaises(ValueError):
                replay.verify(s, [1])
        self.job.assert_not_called()

    def test_neural_difference_limit_is_inclusive_per_cell(self):
        j = next(i for i, c in enumerate(replay.COLUMNS) if c not in replay.CORE_COLUMNS)
        g, arm = replay.COLUMNS[j].split('/')
        for delta in (2, -2, 3, -3):
            s = example()
            s['block_scores'][0][j] += delta
            s['totals'][g][arm]['correct'] += delta
            if abs(delta) == 2:  # 2 of 200 is exactly one percentage point
                replay.verify(s, [0])
            else:
                with self.assertRaisesRegex(ValueError, 'exceeds 1 pp'):
                    replay.verify(s, [0])
            self.assertIn(f'difference {-delta/2:+.6f} pp', self.output.getvalue())

    def test_neural_denominators_checked_before_and_during_replay(self):
        j = next(i for i, c in enumerate(replay.COLUMNS) if c not in replay.CORE_COLUMNS)
        g, arm = replay.COLUMNS[j].split('/')
        s = example()
        s['block_denominators'][1][j] += 1
        with self.assertRaisesRegex(ValueError, 'Block sum'):
            replay.verify(s, [0])
        self.job.assert_not_called()
        s['totals'][g][arm]['n'] += 1
        with self.assertRaisesRegex(ValueError, 'denominator mismatch'):
            replay.verify(s, [1])

    def test_export_matches_first_retrained_model(self):
        s = example()
        with self.assertRaisesRegex(ValueError, 'Published model'):
            replay.verify(s, [1], model=dict(weights=[123]))
        self.job.assert_not_called()
        replay.verify(s, [0], model=dict(weights=[1299500]))
        s['model_digest'] = run.fingerprint(dict(weights=[123]))
        with self.assertRaisesRegex(ValueError, 'CPU-trained model'):
            replay.verify(s, [0], model=dict(weights=[123]))

    def test_unsampled_scores_and_replay_mismatch(self):
        s = example()
        s['block_scores'][1][0] += 1
        with self.assertRaisesRegex(ValueError, 'Block sum'):
            replay.verify(s, [0])
        self.job.assert_not_called()
        group, method = s['score_columns'][0].split('/')
        s['totals'][group][method]['correct'] += 1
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
