"""Exercise the 012 run limits and recovery without a GPU or real alarms."""
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import glide_run as run
import glide_verify as replay


def read(out, name='summary.json'):
    return json.loads((out/name).read_text())


def record(base, machines):
    core = dict(example=base)
    scores, totals = [], {}
    for i, column in enumerate(replay.COLUMNS):
        group, arm = column.split('/')
        value = 40 + (base//100 + i) % 100
        totals.setdefault(group, {})[arm] = dict(correct=value, n=200)
        scores.append(value)
    return dict(base=base, per_condition=machines, core=core, totals=totals,
                comparisons=machines*run.COMPARISONS, scores=scores,
                model=dict(seed=base, weights=[[0., 0.75]]))


def phases():
    return dict(fit_vision=0.5, fit_motion=0.25, control=0.125, planning=0.25)


def sample(base, machines, torch, verify, guard):
    guard()
    return record(base, machines), phases()


class GlideRunTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        run.RUNS.mkdir(exist_ok=True)
        tmp = TemporaryDirectory(dir=run.RUNS)
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.cfg = run.settings('pilot')
        self.identity = dict(settings=self.cfg)
        self.enterContext(patch('glide_run.arm'))
        smoke = record(self.cfg['smoke_base'], 4)
        self.ref = self.enterContext(patch('glide_run.REFERENCE'))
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
            self.assertEqual(status['status'], 'checking' if args[3] else 'timing')
            self.assertEqual((status['phase'], status['completed']), ('smoke', 0))
            self.assertEqual(status['totals'], {})
            return sample(*args)

        with patch('glide_run.block', side_effect=observe) as job, \
             patch('glide_run.time.perf_counter', side_effect=[10, 12]):
            report = run.smoke(self.out, self.identity, None, run.clock())
        self.assertEqual(job.call_args_list[0].args[:4], (1399800, 4, None, True))
        self.assertEqual(job.call_args_list[1].args[:4], (1399400, 4, None, False))
        self.assertEqual(report['status'], 'ready')
        self.assertEqual(report['estimated_full_seconds'], run.estimate(2, 2))
        self.assertEqual((report['machines_per_second'], report['parity_comparisons'],
                          report['cuda_cpu_comparisons']), (2, 4*run.COMPARISONS, 0))
        status = read(self.out, 'live.json')
        self.assertEqual((status['status'], status['machines_per_second']), ('ready', 2))
        self.assertEqual(status['estimated_full_seconds'], report['estimated_full_seconds'])
        self.assertFalse((self.out/'model.json').exists())
        self.ref.read_text.return_value = json.dumps(dict(digest='wrong', comparisons=4*run.COMPARISONS))
        with patch('glide_run.block', side_effect=sample) as job, \
             self.assertRaisesRegex(AssertionError, 'CPU reference'):
            run.smoke(self.out, self.identity, None, run.clock())
        self.assertEqual(job.call_count, 1)
        self.assertEqual(read(self.out, 'live.json')['status'], 'failed')

    def test_measured_refusal(self):
        gpu = Mock()
        cfg = run.settings('overnight')
        with patch('glide_run.block', side_effect=sample) as job, \
             patch('glide_run._resources', return_value={}), \
             patch('glide_run.time.perf_counter', side_effect=[10, 3010]), \
             self.assertRaisesRegex(TimeoutError, 'eight-hour'):
            run.smoke(self.out, dict(settings=cfg), gpu, run.clock())
        self.assertEqual(job.call_args_list[0].args[:4], (1399800, 4, gpu, True))
        self.assertEqual(job.call_args_list[1].args[:4], (1399900, cfg['machines'], gpu, False))
        self.assertEqual(gpu.cuda.synchronize.call_count, 2)
        report = read(self.out, 'smoke.json')
        self.assertEqual(report['status'], 'too_long')
        self.assertEqual(report['cuda_cpu_comparisons'], 4*run.COMPARISONS)
        self.assertGreater(report['estimated_full_seconds'], run.LIMIT)
        self.assertEqual(read(self.out, 'live.json')['status'], 'too_long')
        with self.assertRaisesRegex(ValueError, 'clearance'):
            run.full(self.out, dict(settings=cfg), gpu)

    def test_partial_reference_cannot_authorize_timing(self):
        pilot = record(1399800, 4)
        pilot['comparisons'] -= 1
        self.ref.read_text.return_value = json.dumps(dict(
            digest=run.fingerprint(pilot['core']), comparisons=pilot['comparisons']))
        with patch('glide_run.block', return_value=(pilot, {})) as job, \
             self.assertRaisesRegex(AssertionError, 'CPU reference'):
            run.smoke(self.out, self.identity, None, run.clock())
        self.assertEqual(job.call_count, 1)
        self.assertFalse((self.out/'plan.gz').exists())

    def test_overnight_requires_gpu_and_complete_parity(self):
        identity = dict(settings=run.settings('overnight'))
        gpu = Mock()
        with patch('glide_run.block') as job:
            with self.assertRaisesRegex(ValueError, 'device'):
                run.smoke(self.out, identity, None, run.clock())
            job.assert_not_called()
        with patch('glide_run.block', side_effect=sample), \
             patch('glide_run._resources', return_value={}), \
             patch('glide_run.time.perf_counter', side_effect=[10, 12]):
            run.smoke(self.out, identity, gpu, run.clock())
        plan = run.restore(self.out/'plan.gz')
        plan['smoke']['cuda_cpu_comparisons'] = 0
        run.publish(self.out, 'smoke.json', plan['smoke'])
        run.checkpoint(self.out/'plan.gz', plan)
        with patch('glide_run.block') as job, self.assertRaisesRegex(ValueError, 'parity'):
            run.full(self.out, identity, gpu)
        job.assert_not_called()

    def test_stop_resume_integrity(self):
        def add(progress, result):
            progress['completed'] += 1
            progress['seeds'].append(result['base'])
            progress['totals'] = dict(test=dict(local=dict(n=4*progress['completed'])))

        def stop_second(*args):
            if args[0] != self.cfg['base']:
                snapshot = read(self.out, 'live.json')
                self.assertEqual((snapshot['status'], snapshot['completed']), ('running', 1))
                self.assertEqual(snapshot['totals']['test']['local']['n'], 4)
                raise KeyboardInterrupt
            return sample(*args)

        self.enterContext(patch('glide_run.blank', lambda: dict(completed=0, seeds=[])))
        self.enterContext(patch('glide_run.accumulate', add))
        self.enterContext(patch('glide_run.summarize', dict))
        self.prepare(self.out)
        plan = run.restore(self.out/'plan.gz')
        with patch('glide_run.block', side_effect=stop_second), self.assertRaises(KeyboardInterrupt):
            run.full(self.out, self.identity, None)
        partial = read(self.out)
        self.assertEqual((partial['status'], partial['completed']), ('stopped', 1))
        self.assertEqual(read(self.out, 'live.json')['status'], 'stopped')
        self.assertFalse((self.out/'block-0001.gz').exists())
        model = read(self.out, 'model.json')
        self.assertEqual(model, dict(seed=1399500, weights=[[0., 0.75]]))
        self.assertEqual(partial['model_digest'], run.fingerprint(model))
        self.assertEqual(partial['timing']['phase_seconds']['fit_vision'], 0.5)
        first = self.out/'block-0000.gz'
        snapshot = first.read_bytes()
        with self.assertRaisesRegex(ValueError, 'resume'):
            run.full(self.out, self.identity, None)
        with self.assertRaisesRegex(ValueError, 'environment'):
            run.full(self.out, dict(self.identity, commit='different'), None, resume=True)
        # Reject an altered export. If a crash prevented the original export,
        # restore it from the completed checkpoint without rerunning block zero.
        run.write(self.out/'model.json', dict(weights=[1]))
        with self.assertRaisesRegex(ValueError, 'Saved model'):
            run.full(self.out, self.identity, None, resume=True)
        (self.out/'model.json').unlink()
        with patch('glide_run.block', side_effect=sample) as job:
            run.full(self.out, self.identity, None, resume=True)
        self.assertEqual(job.call_count, 1)
        self.assertEqual(job.call_args.kwargs, {})
        self.assertEqual(run.restore(self.out/'plan.gz'), plan)
        self.assertEqual(first.read_bytes(), snapshot)
        final = read(self.out)
        self.assertEqual((final['status'], final['completed']), ('complete', 2))
        self.assertEqual(final['seeds'], [1399500, 1399600])
        self.assertEqual(read(self.out, 'model.json'), model)
        self.assertEqual(final['model_digest'], partial['model_digest'])
        timing = final['timing']
        self.assertEqual(timing['phase_seconds']['fit_vision'], 1)
        self.assertEqual(timing['fit_seconds'], 1.5)
        self.assertEqual(timing['phase_seconds']['planning'], 0.5)
        self.assertEqual(timing['worlds'], 8)
        self.assertNotIn('model_fits', timing)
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
        a = run.timing_sample(dict(fit_vision=1, planning=0.25), 2, 0.9)
        b = run.timing_sample(dict(fit_vision=2, planning=0.5), 3, 1.5)
        t = run.timing_summary([a, b], 8, 10)
        self.assertEqual(t['phase_seconds'], dict(fit_vision=3, planning=0.75))
        self.assertEqual(t['phase_seconds_per_block']['fit_vision'], 1.5)
        self.assertEqual(t['phase_seconds_per_machine']['fit_vision'], 3/16)
        self.assertEqual(t['block_phase_seconds'], [a['phase_seconds'], b['phase_seconds']])
        self.assertEqual(t['block_cpu_seconds'], [0.9, 1.5])
        self.assertEqual((t['compute_seconds'], t['process_cpu_seconds']), (5, 2.4))
        self.assertEqual((t['machines_per_second'], t['elapsed_machines_per_second']), (3.2, 1.6))
        self.assertIsNone(run.timing_summary([], 8, 0)['machines_per_second'])
        for value in (-0.1, float('inf'), float('nan')):
            with self.assertRaisesRegex(ValueError, 'timing'):
                run.timing_sample(dict(fit_vision=value), 1, 1)

    def test_output_budget_includes_trained_model(self):
        payload = dict(weights='a'*(run.PUBLIC//3))
        run.publish(self.out, 'smoke.json', payload)
        run.export_model(self.out, payload)
        with self.assertRaisesRegex(ValueError, 'size limit'):
            run.publish(self.out, 'summary.json', payload)

    def test_model_roundtrip_with_standalone_reader(self):
        import numpy as np
        import glide_model as model
        import glide_vision as vision

        rng = np.random.default_rng(23)
        actions = rng.integers(0, 5, (1, 128))
        xy = np.zeros((1, 129, 2))
        xy[:, 1:] = np.cumsum(model.BUTTONS[actions], axis=1) % 32
        frames = vision.render(vision.scene(23, 1), xy, rng)
        trained = model.export(model.fit(frames, actions))
        self.assertEqual(run.export_model(self.out, trained), run.fingerprint(trained))
        restored = model.export(model.read(self.out/'model.json'))
        self.assertEqual(replay.model_difference(restored, trained), 0)

    def test_reject_missing_weights_before_checkpoint(self):
        self.prepare(self.out)
        data, times = sample(self.cfg['base'], 4, None, False, lambda: None)
        del data['model']
        with patch('glide_run.block', return_value=(data, times)), \
             self.assertRaisesRegex(ValueError, 'Missing trained model'):
            run.full(self.out, self.identity, None)
        self.assertFalse((self.out/'block-0000.gz').exists())
        self.assertEqual(read(self.out)['completed'], 0)

    def test_invalid_count_rejected_before_checkpoint(self):
        self.prepare(self.out)
        data = record(self.cfg['base'], 4)
        group, method = replay.COLUMNS[0].split('/')
        data['totals'][group][method]['n'] = 0
        with patch('glide_run.block', return_value=(data, phases())), \
             self.assertRaisesRegex(ValueError, 'Invalid count'):
            run.full(self.out, self.identity, None)
        self.assertFalse((self.out/'block-0000.gz').exists())
        self.assertEqual(read(self.out)['completed'], 0)

    def test_deadline_and_output_limits(self):
        self.assertEqual((run.LIMIT, run.WATCHDOG), (8*3600, 25*60))
        first = dict(wall=10., boot=20.)
        for now in (dict(wall=110., boot=21.), dict(wall=12., boot=120.)):
            with patch('glide_run.clock', return_value=now):
                self.assertEqual(run.remaining(first), run.LIMIT-100)
        origin = run.clock()
        origin['wall'] -= run.LIMIT-90
        self.prepare(self.out, origin)
        with patch('glide_run.block') as job, self.assertRaises(TimeoutError):
            run.full(self.out, self.identity, None, resume=True)
        job.assert_not_called()
        self.assertEqual(read(self.out)['status'], 'insufficient_time')
        self.assertEqual(read(self.out, 'live.json')['status'], 'insufficient_time')
        cfg = run.settings('overnight')
        self.assertEqual((cfg['base'], cfg['stride']), (1_400_000, 100))
        self.assertEqual((cfg['blocks'], cfg['machines'], cfg['smoke_machines']), (32, 64, 4))
        self.assertEqual((cfg['device'], cfg['training_device']), ('cuda', 'cpu'))
        self.assertEqual((self.cfg['base'], self.cfg['blocks'], self.cfg['machines']),
                         (1399500, 2, 4))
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
        with patch('glide_run.block') as job, self.assertRaisesRegex(ValueError, 'plan'):
            run.full(self.out, self.identity, None, resume=True)
        job.assert_not_called()
        path.rename(self.out/'block-0001.gz')
        with self.assertRaisesRegex(ValueError, 'sequence'):
            run.full(self.out, self.identity, None, resume=True)

    def test_failure_leaves_only_screened_metrics_in_live_file(self):
        self.prepare(self.out)
        with patch('glide_run.block', side_effect=RuntimeError('private detail')), \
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


def sample_replay(base, machines):
    return record(base, machines), phases()


def example():
    cfg = run.settings('pilot')
    records = [record(cfg['base']+100*i, cfg['machines'])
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
        self.job = self.enterContext(patch('glide_verify.block', side_effect=sample_replay))

    def test_replay_fixed_seeds_and_repeat_sample(self):
        replay.verify(example(), [1])
        self.assertEqual(self.job.call_args_list,
                         [call(1399600, 4)])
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
        for field in ('study', 'machines', 'blocks', 'base', 'stride', 'profile',
                      'device', 'training_device'):
            s = example()
            s['identity']['settings'][field] = 0
            with self.assertRaises(ValueError):
                replay.verify(s, [1])
        self.job.assert_not_called()

    def test_difference_limit_is_inclusive_per_cell(self):
        j = 0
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

    def test_denominators_checked_before_and_during_replay(self):
        j = 0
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
        replay.verify(s, [0], model=dict(seed=1399500, weights=[[0., 0.75]]))
        s['model_digest'] = run.fingerprint(dict(weights=[123]))
        with self.assertRaisesRegex(ValueError, 'CPU-trained model'):
            replay.verify(s, [0], model=dict(weights=[123]))

    def test_cli_requires_adjacent_model_even_on_later_blocks(self):
        run.RUNS.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=run.RUNS) as tmp, redirect_stderr(StringIO()):
            summary = Path(tmp)/'summary.json'
            run.write(summary, example())
            args = ['glide_verify.py', '--summary', str(summary), '--indices', '1']
            with patch('sys.argv', args):
                with self.assertRaises(SystemExit):
                    replay.main()
                self.job.assert_not_called()
                run.write(summary.with_name('model.json'), record(1399500, 4)['model'])
                replay.main()
                self.job.assert_called_once_with(1399600, 4)

    def test_model_tolerance_and_exact_structure(self):
        s = example()
        for drift in (1e-5, -1e-5, 1.01e-5, -1.01e-5):
            model = dict(seed=1399500, weights=[[drift, 0.75]])
            s['model_digest'] = run.fingerprint(model)
            if abs(drift) <= 1e-5:
                replay.verify(s, [0], model=model)
            else:
                with self.assertRaisesRegex(ValueError, 'CPU-trained model'):
                    replay.verify(s, [0], model=model)
        trained = record(1399500, 4)['model']
        for changed in (dict(seed=1399501), dict(seed=1399500.), dict(extra=1),
                        dict(weights=[[0, 0.75]]), dict(weights=[0., 0.75]),
                        dict(weights=[[0., 0.75, 0.]]), dict(weights=[[float('nan'), 0.75]])):
            with self.assertRaisesRegex(ValueError, 'CPU-trained model'):
                replay.model_difference(dict(trained, **changed), trained)

    def test_unsampled_scores_and_replay_mismatch(self):
        s = example()
        s['block_scores'][1][0] += 3
        with self.assertRaisesRegex(ValueError, 'Block sum'):
            replay.verify(s, [0])
        self.job.assert_not_called()
        group, method = s['score_columns'][0].split('/')
        s['totals'][group][method]['correct'] += 3
        with self.assertRaisesRegex(ValueError, 'exceeds 1 pp'):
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
