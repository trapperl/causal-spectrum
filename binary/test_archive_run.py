"""Exercise 026 job control and public verification on synthetic block records."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from glide_experiment import fixture
from night_store import write
import archive_run as run
import archive_verify as replay


def synthetic(study, base, n, torch=None, verify=False, guard=lambda: None):
    """Only the fixed smoke digest comes from a real planning fixture."""
    guard()
    core = fixture(base, n) if base == 2799800 else dict(seed=base)
    scores, totals = [], {}
    for i, column in enumerate(replay.columns(study)):
        group, arm = column.split('/')
        correct = (i*13 + 11*(base//100)) % 100 + 30
        scores.append(correct)
        totals.setdefault(group, {})[arm] = dict(correct=correct, n=200+len(group))
    return (dict(study=study, base=base, per_condition=n, comparisons=n*replay.comparisons(study),
                 core=core, scores=scores, totals=totals,
                 model=dict(seed=base, term=[1, 2], weights=[0., 1.])),
            dict(fit=.03, planning=.04, other=.105))


def read(out, name='summary.json'):
    return json.loads((out/name).read_text())


class RunTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        run.RUNS.mkdir(exist_ok=True)
        self.out = Path(self.enterContext(TemporaryDirectory(dir=run.RUNS)))
        self.identity = dict(settings=run.settings('026', 'pilot'))
        self.enterContext(patch('archive_run.arm'))
        self.job = self.enterContext(patch('archive_run.block', side_effect=synthetic))

    def prepare(self):
        return run.smoke(self.out, self.identity, None, run.clock())

    def complete(self):
        self.prepare()
        run.full(self.out, self.identity, None)
        return read(self.out)

    def test_profile_separation_and_limits(self):
        self.assertEqual((run.LIMIT, run.WATCHDOG, run.CAP), (5400, 1500, 2**31))
        for profile, base, count, n, device in [('pilot', 2799500, 2, 32, 'cpu'),
                                                ('overnight', 2800000, 16, 256, 'cuda')]:
            cfg = run.settings('026', profile)
            self.assertEqual((cfg['base'], cfg['timing_base'], cfg['stride']), (base, base-100, 100))
            self.assertEqual((cfg['smoke_base'], cfg['smoke_machines']), (2799800, 16))
            self.assertEqual((cfg['blocks'], cfg['machines'], cfg['device']), (count, n, device))
            self.assertEqual(cfg['training_device'], 'cpu')
        for args in [('025', 'pilot'), ('026', 'full'), (26, 'overnight')]:
            with self.assertRaises(ValueError):
                run.settings(*args)

    def test_overnight_device_and_revision_checks(self):
        cfg = run.settings('026', 'overnight')
        with self.assertRaisesRegex(ValueError, 'device'):
            run.smoke(self.out, dict(settings=cfg), None, run.clock())
        with patch('night_run.revision', return_value='a'*40), \
                self.assertRaisesRegex(ValueError, 'reviewed code commit'):
            run.environment(cfg, 'b'*40)
        gpu = Mock()
        gpu.cuda.is_available.return_value = False
        with patch('night_run.revision', return_value='a'*40), \
                patch.dict('sys.modules', torch=gpu), \
                self.assertRaisesRegex(RuntimeError, 'CUDA unavailable'):
            run.environment(cfg, 'a'*40)
        with patch('scientist_run._env', return_value=(dict(versions=dict(device='other')), gpu)), \
                self.assertRaisesRegex(ValueError, '4090'):
            run.environment(cfg, 'a'*40)
        self.job.assert_not_called()

    def test_lock_precedes_environment_check(self):
        args = ['archive_run.py', '--study', '026', '--profile', 'overnight',
                '--commit', 'a'*40, '--out', str(self.out), '--stage', 'smoke']
        with patch('sys.argv', args), patch('archive_run.signal'), \
                patch('archive_run.lock', side_effect=RuntimeError('busy')) as lock, \
                patch('archive_run.environment') as env, self.assertRaisesRegex(RuntimeError, 'busy'):
            run.main()
        lock.assert_called_once_with(self.out, run.RUNS/'.night-gpu.lock')
        env.assert_not_called()

    def test_environment_covers_source_and_reference(self):
        with patch('scientist_run._env', return_value=({}, None)), \
                patch('archive_run.fingerprint', wraps=run.fingerprint) as digest:
            identity, _ = run.environment(self.identity['settings'], None)
            files = digest.call_args.args[0]
        for name in ('archive_run', 'archive_verify', 'archive_experiment'):
            self.assertIn(name+'.py', files)
        for key in ('scientist_code', 'scientist_reference', 'cumulative_code',
                    'cumulative_reference', 'archive_code', 'archive_reference'):
            self.assertEqual(len(identity[key]), 64)

    def test_smoke_reference_and_clearance(self):
        ref = read(run.REFERENCE.parent, run.REFERENCE.name)
        self.assertEqual(ref['digest'], run.fingerprint(fixture(2799800, 16)))
        self.assertEqual(replay.comparisons('026'), 625*(5+6))
        self.assertEqual(ref['comparisons'], {'026': 110000})
        smoke = self.prepare()
        self.assertEqual(smoke['parity_comparisons'], ref['comparisons']['026'])
        self.assertEqual(smoke['cuda_cpu_comparisons'], 0)
        self.assertEqual(self.job.call_args_list[0].args[:5], ('026', 2799800, 16, None, True))
        self.assertEqual(self.job.call_args_list[1].args[:5], ('026', 2799400, 32, None, False))
        self.assertFalse((self.out/'model.json').exists())
        plan = run.restore(self.out/'plan.gz')
        plan['smoke']['parity_comparisons'] -= 1
        write(self.out/'smoke.json', plan['smoke'])
        run.checkpoint(self.out/'plan.gz', plan)
        with self.assertRaisesRegex(ValueError, 'parity'):
            run.full(self.out, self.identity, None)

    def test_missing_comparison_stops_before_timing(self):
        record, times = synthetic('026', 2799800, 16)
        record['comparisons'] -= 1
        self.job.side_effect = [(record, times)]
        with self.assertRaisesRegex(AssertionError, 'CPU reference'):
            self.prepare()
        self.assertEqual(read(self.out, 'live.json')['status'], 'failed')
        self.assertFalse((self.out/'plan.gz').exists())

    def test_overnight_timing_refuses_over_budget(self):
        gpu = Mock()
        gpu.cuda.max_memory_reserved.return_value = 0
        identity = dict(settings=run.settings('026', 'overnight'))
        with patch('archive_run.time.perf_counter', side_effect=[10, 3010]), \
                self.assertRaisesRegex(TimeoutError, '90-minute'):
            run.smoke(self.out, identity, gpu, run.clock())
        self.assertEqual(self.job.call_args_list[1].args[:5], ('026', 2799900, 256, gpu, False))
        report = read(self.out, 'smoke.json')
        self.assertEqual(report['cuda_cpu_comparisons'], 16*replay.comparisons('026'))
        self.assertGreater(report['estimated_full_seconds'], run.LIMIT)
        self.assertEqual(read(self.out, 'live.json')['status'], 'too_long')
        with self.assertRaisesRegex(ValueError, 'clearance'):
            run.full(self.out, identity, gpu)

    def test_overnight_uses_sixteen_independent_sequences(self):
        gpu = Mock()
        gpu.cuda.max_memory_reserved.return_value = 0
        identity = dict(settings=run.settings('026', 'overnight'))
        smoke = run.smoke(self.out, identity, gpu, run.clock())
        run.full(self.out, identity, gpu)
        calls = self.job.call_args_list[2:]  # exclude smoke and timing
        bases = [2800000 + 100*i for i in range(16)]
        self.assertEqual([c.args[:3] for c in calls], [('026', b, 256) for b in bases])
        summary = read(self.out)
        self.assertEqual(summary['timing']['worlds'], 4096)
        self.assertEqual(summary['timing']['evaluation_worlds'], 4096)
        self.assertEqual(summary['completed'], 16)
        self.assertTrue(all(p['blocks'] == 16 for p in summary['paired'].values()))
        replay.check_smoke(summary, smoke)
        with patch('archive_verify.block', side_effect=synthetic) as job:
            replay.verify(summary, [0, 15], model=read(self.out, 'model.json'))
            self.assertEqual([c.args[1] for c in job.call_args_list], [bases[0], bases[-1]])

    def test_bad_timing_cannot_inflate_throughput(self):
        summary = self.complete()
        smoke = read(self.out, 'smoke.json')
        with self.assertRaisesRegex(ValueError, 'estimate'):
            replay.check_smoke(summary, dict(smoke, timing_seconds=9000.))
        with self.assertRaisesRegex(ValueError, 'estimate'):
            replay.check_smoke(summary, dict(smoke, machines_per_second=1.e9))
        with self.assertRaisesRegex(ValueError, 'estimate'):
            replay.check_smoke(summary, dict(smoke, phase_seconds=dict(smoke['phase_seconds'], fit=-1.)))
        with patch('archive_verify.block') as job:
            for field in ('worlds', 'evaluation_worlds', 'machines_per_second', 'fit_seconds'):
                bad = deepcopy(summary)
                bad['timing'][field] += 1
                with self.assertRaisesRegex(ValueError, 'timing'):
                    replay.verify(bad, [1])
            job.assert_not_called()

    def test_original_deadline_survives_pauses(self):
        self.prepare()
        before = run.restore(self.out/'plan.gz')['start']
        for key in ('wall', 'boot'):
            after = dict(before)
            after[key] += run.LIMIT-10
            with patch('inquiry_run.clock', return_value=after):
                with self.assertRaisesRegex(TimeoutError, 'original deadline'):
                    run.full(self.out, self.identity, None, resume=True)
            self.assertEqual(read(self.out)['status'], 'insufficient_time')
            self.assertEqual(run.restore(self.out/'plan.gz')['start'], before)

    def test_recovery_restarts_at_first_missing_block(self):
        self.prepare()
        self.job.side_effect = [synthetic('026', 2799500, 32), KeyboardInterrupt]
        with self.assertRaises(KeyboardInterrupt):
            run.full(self.out, self.identity, None)
        partial = read(self.out)
        self.assertEqual((partial['completed'], partial['status']), (1, 'stopped'))
        self.assertEqual(read(self.out, 'live.json')['totals'], partial['totals'])
        first = self.out/'block-0000.gz'
        snapshot = first.read_bytes()
        with self.assertRaisesRegex(ValueError, 'resume'):
            run.full(self.out, self.identity, None)
        with self.assertRaisesRegex(ValueError, 'environment'):
            run.full(self.out, dict(self.identity, commit='changed'), None, resume=True)
        write(self.out/'model.json', dict(wrong=True))
        with self.assertRaisesRegex(ValueError, 'Saved model'):
            run.full(self.out, self.identity, None, resume=True)
        (self.out/'model.json').unlink()
        self.job.reset_mock()
        self.job.side_effect = synthetic
        run.full(self.out, self.identity, None, resume=True)
        self.assertEqual(first.read_bytes(), snapshot)
        self.assertEqual(self.job.call_count, 1)
        self.assertEqual(self.job.call_args.args[:3], ('026', 2799600, 32))
        summary = read(self.out)
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(summary['timing']['worlds'], 64)
        self.assertAlmostEqual(summary['timing']['fit_seconds'], .06)
        self.assertEqual(summary['timing']['phase_seconds']['planning'], .08)
        self.assertEqual(summary['model_digest'], partial['model_digest'])
        self.assertEqual(read(self.out, 'model.json')['seed'], 2799500)
        self.assertEqual(read(self.out, 'live.json')['totals'], summary['totals'])
        first.write_bytes(b'partial write')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            run.full(self.out, self.identity, None, resume=True)

    def test_denominators_fixed_for_every_column(self):
        self.prepare()
        r, t = synthetic('026', 2799600, 32)
        g, a = replay.columns('026')[0].split('/')
        r['totals'][g][a]['n'] += 1
        self.job.side_effect = [synthetic('026', 2799500, 32), (r, t)]
        with self.assertRaisesRegex(ValueError, 'Denominators'):
            run.full(self.out, self.identity, None)
        self.assertEqual(read(self.out)['completed'], 1)
        self.assertFalse((self.out/'block-0001.gz').exists())

    def test_oversized_model_rejected(self):
        self.prepare()
        r, t = synthetic('026', 2799500, 32)
        r['model']['extra'] = 'x'*replay.MODEL_LIMIT
        self.job.side_effect = [(r, t)]
        with self.assertRaisesRegex(ValueError, '128 KiB'):
            run.full(self.out, self.identity, None)
        self.assertFalse((self.out/'block-0000.gz').exists())
        self.assertEqual(read(self.out)['status'], 'failed')

    def test_cpu_replay_and_first_model(self):
        summary = self.complete()
        model = read(self.out, 'model.json')
        with patch('archive_verify.block', side_effect=synthetic) as job:
            replay.verify(summary, [0, 1], model=model)
            self.assertEqual([c.args for c in job.call_args_list],
                             [('026', 2799500, 32), ('026', 2799600, 32)])
            model['weights'][0] += 1e-5
            with self.assertRaisesRegex(ValueError, 'Published model'):
                replay.verify(summary, [0], model=model)
            summary['model_digest'] = run.fingerprint(model)
            replay.verify(summary, [0], model=model)
            model['term'][1] = 1
            summary['model_digest'] = run.fingerprint(model)
            with self.assertRaisesRegex(ValueError, 'CPU-trained model'):
                replay.verify(summary, [0], model=model)

    def test_replay_all_checks_saved_model(self):
        self.complete()
        args = ['archive_verify.py', '--summary', str(self.out/'summary.json'), '--all']
        with patch('sys.argv', args), patch('archive_verify.block', side_effect=synthetic) as job:
            replay.main()
            self.assertEqual(job.call_count, 2)
            job.reset_mock()
            smoke = read(self.out, 'smoke.json')
            write(self.out/'smoke.json', dict(smoke, parity_comparisons=0))
            with patch('sys.stderr', StringIO()), self.assertRaises(SystemExit):
                replay.main()
            job.assert_not_called()
            write(self.out/'smoke.json', smoke)
            write(self.out/'model.json', {'seed': 0})
            with patch('sys.stderr', StringIO()), self.assertRaises(SystemExit):
                replay.main()
            job.assert_not_called()

    def test_replay_checks_unsampled_scores_and_pairs(self):
        summary = self.complete()
        key = next(iter(summary['paired']))
        with patch('archive_verify.block') as job:
            for field in ('wins', 'ties', 'gain', 'se', 'blocks'):
                bad = deepcopy(summary)
                bad['paired'][key][field] += 1
                with self.assertRaises(ValueError):
                    replay.verify(bad, [1])
            for bad in (dict(summary, paired={}), dict(summary, rates={}),
                        dict(summary, score_columns=[]), dict(summary, digest='0'*64),
                        dict(summary, smoke='0'*64)):
                with self.assertRaises(ValueError):
                    replay.verify(bad, [1])
            summary['block_scores'][0][0] += 1
            with self.assertRaisesRegex(ValueError, 'Block sum'):
                replay.verify(summary, [1])
            job.assert_not_called()

    def test_cpu_replay_tolerance_is_per_cell(self):
        summary = self.complete()
        g, a = replay.columns('026')[0].split('/')
        n = summary['block_denominators'][0][0]
        for extra in (0, 1):
            rec, phases = synthetic('026', 2799500, 32)
            rec['scores'][0] += n//100 + extra
            rec['totals'][g][a]['correct'] = rec['scores'][0]
            with patch('archive_verify.block', return_value=(rec, phases)):
                if extra:
                    with self.assertRaisesRegex(ValueError, 'exceeds 1 pp'):
                        replay.verify(summary, [0])
                else:
                    replay.verify(summary, [0])


if __name__ == '__main__':
    unittest.main()
