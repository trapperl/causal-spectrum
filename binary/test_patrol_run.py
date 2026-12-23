"""Check patrol run, pause, recovery and public replay using synthetic counts."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import patrol_run as run
import patrol_verify as replay
from glide_experiment import fixture
from night_store import write


def data(study, base, n, torch=None, verify=False, guard=lambda: None):
    """The fixed 4-world smoke fixture is real. Other data are small test records."""
    guard()
    core = fixture(base, n) if base == 1599800 else dict(seed=base)
    scores, totals = [], {}
    for i, column in enumerate(replay.COLUMNS):
        group, arm = column.split('/')
        size = 200 + len(group) + int(study)
        correct = (i*13 + 11*(base//100)) % 100 + 30
        scores.append(correct)
        totals.setdefault(group, {})[arm] = dict(correct=correct, n=size)
    return (dict(study=study, base=base, per_condition=n, comparisons=n*run.COMPARISONS,
                 core=core, scores=scores, totals=totals,
                 model=dict(seed=base, selected=True, study=study,
                            weights=[[0., 1.]], camera=[1, 0, 0])),
            dict(fit_vision=.02, fit_motion=.01, vision=.09,
                 learning=.01, planning=.04, other=.005))


def read(out, name='summary.json'):
    return json.loads((out/name).read_text())


class RunTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        run.RUNS.mkdir(exist_ok=True)
        tmp = self.enterContext(TemporaryDirectory(dir=run.RUNS))
        self.out = Path(tmp)
        self.identity = dict(settings=run.settings('014', 'pilot'))
        self.enterContext(patch('patrol_run.arm'))
        self.job = self.enterContext(patch('patrol_run.block', side_effect=data))

    def prepare(self):
        return run.smoke(self.out, self.identity, None, run.clock())

    def complete(self):
        self.prepare()
        run.full(self.out, self.identity, None)
        return read(self.out)

    def test_all_studies_have_disjoint_blocks_and_a_shared_smoke_seed(self):
        used = {1599800}
        self.assertEqual(run.STUDIES, ('014', '015', '016', '017', '018'))
        for study in run.STUDIES:
            for profile in ('pilot', 'overnight'):
                cfg = run.settings(study, profile)
                main = (int(study)+2)*100_000
                pilot = profile == 'pilot'
                self.assertEqual(cfg['base'], main-500 if pilot else main)
                self.assertEqual(cfg['timing_base'], main-600 if pilot else main-100)
                self.assertEqual((cfg['smoke_base'], cfg['smoke_machines']), (1599800, 4))
                seeds = [cfg['timing_base']] + [cfg['base']+100*j for j in range(cfg['blocks'])]
                self.assertEqual(len(seeds), 3 if pilot else 17)
                for seed in seeds:
                    self.assertNotIn(seed, used)
                    used.add(seed)
        for invalid in ('013', 14, '15', '019'):
            with self.assertRaises(ValueError):
                run.settings(invalid, 'overnight')

    def test_replay_infers_study_for_every_pilot(self):
        root = self.out
        with patch('patrol_verify.block', side_effect=data) as job:
            for study in run.STUDIES:
                self.identity = dict(settings=run.settings(study, 'pilot'))
                self.out = root / study
                self.out.mkdir()
                summary = self.complete()
                model = read(self.out, 'model.json')
                self.assertEqual(model['study'], study)
                seed = self.identity['settings']['base']
                job.reset_mock()
                replay.verify(summary, [0], model=model)
                job.assert_called_once_with(study, seed, 4)

    def test_mixing_studies_rejected(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'environment'):
            run.full(self.out, dict(settings=run.settings('018', 'pilot')), None)
        self.job.side_effect = [data('015', 1599500, 4)]
        with self.assertRaisesRegex(ValueError, 'Wrong block'):
            run.full(self.out, self.identity, None)
        self.assertFalse((self.out/'block-0000.gz').exists())
        self.job.side_effect = data
        run.full(self.out, self.identity, None, resume=True)
        summary = read(self.out)
        summary['identity']['settings']['study'] = '018'
        with patch('patrol_verify.block') as job, self.assertRaises(ValueError):
            replay.verify(summary, [1])
        job.assert_not_called()

    def test_deadline_includes_pauses_and_retains_the_smoke_epoch(self):
        self.prepare()
        before = run.restore(self.out/'plan.gz')['start']
        for key in ('wall', 'boot'):
            after = dict(before)
            after[key] += run.LIMIT-10
            with patch('patrol_run.clock', return_value=after):
                self.assertAlmostEqual(run.remaining(before), 10., places=4)
                with self.assertRaisesRegex(TimeoutError, 'original deadline'):
                    run.full(self.out, self.identity, None, resume=True)
            self.assertEqual(read(self.out)['status'], 'insufficient_time')
            self.assertEqual(run.restore(self.out/'plan.gz')['start'], before)

    def test_cli_requests_gpu_lock_before_checking_hardware(self):
        args = ['patrol_run.py', '--study', '017', '--profile', 'overnight',
                '--commit', 'a'*40, '--out', str(self.out), '--stage', 'smoke']
        with patch('sys.argv', args), patch('patrol_run.signal'), \
                patch('patrol_run.lock', side_effect=RuntimeError('busy')) as lock, \
                patch('patrol_run.environment') as env, \
                self.assertRaisesRegex(RuntimeError, 'busy'):
            run.main()
        lock.assert_called_once_with(self.out, run.RUNS/'.night-gpu.lock')
        env.assert_not_called()

    def test_seed_ranges_and_limits(self):
        cfg = run.settings('014', 'overnight')
        self.assertEqual((run.LIMIT, run.WATCHDOG, run.CAP), (5400, 1500, 2**31))
        self.assertEqual((cfg['study'], cfg['device'], cfg['training_device']),
                         ('014', 'cuda', 'cpu'))
        self.assertEqual((cfg['blocks'], cfg['machines'], cfg['stride']), (16, 32, 100))
        self.assertEqual(cfg['base'], 1_600_000)
        self.assertLess(cfg['blocks']*run.CHECKPOINT_SIZE, 19_000_000_000)
        with self.assertRaisesRegex(ValueError, 'device'):
            run.smoke(self.out, dict(settings=cfg), None, run.clock())
        with patch('night_run.revision', return_value='a'*40), self.assertRaisesRegex(
                ValueError, 'reviewed code commit'):
            run.environment(cfg, 'b'*40)
        with patch('patrol_run._env', return_value=(
                dict(versions=dict(device='unrelated GPU')), Mock())), self.assertRaisesRegex(
                ValueError, '4090'):
            run.environment(cfg, 'a'*40)
        self.job.assert_not_called()

    def test_smoke_checks_parity_and_projection(self):
        with patch('patrol_run.time.perf_counter', side_effect=[1, 3]):
            smoke = self.prepare()
        self.assertEqual((smoke['parity_comparisons'], smoke['cuda_cpu_comparisons']),
                         (1_922_500, 0))
        self.assertEqual(smoke['estimated_full_seconds'], run.estimate(2, 2))
        self.assertEqual(self.job.call_args_list[0].args[:5], ('014', 1599800, 4, None, True))
        self.assertEqual(self.job.call_args_list[1].args[:5], ('014', 1599400, 4, None, False))
        self.assertFalse((self.out/'model.json').exists())
        plan = run.restore(self.out/'plan.gz')
        plan['smoke']['parity_comparisons'] -= 1
        write(self.out/'smoke.json', plan['smoke'])
        run.checkpoint(self.out/'plan.gz', plan)
        with self.assertRaisesRegex(ValueError, 'parity'):
            run.full(self.out, self.identity, None)

    def test_reject_partial_comparison_before_timing(self):
        record, times = data('014', 1599800, 4)
        record['comparisons'] -= 1
        self.job.side_effect = [(record, times)]
        with self.assertRaisesRegex(AssertionError, 'CPU reference'):
            self.prepare()
        self.assertEqual(read(self.out, 'live.json')['status'], 'failed')
        self.assertFalse((self.out/'plan.gz').exists())

    def test_overnight_timing_refuses_over_budget(self):
        gpu = Mock()
        gpu.cuda.max_memory_reserved.return_value = 0
        identity = dict(settings=run.settings('014', 'overnight'))
        with patch('patrol_run.time.perf_counter', side_effect=[10, 3010]), \
                self.assertRaisesRegex(TimeoutError, '90-minute'):
            run.smoke(self.out, identity, gpu, run.clock())
        self.assertEqual(self.job.call_args_list[1].args[:5], ('014', 1599900, 32, gpu, False))
        report = read(self.out, 'smoke.json')
        self.assertEqual(report['cuda_cpu_comparisons'], 1_922_500)
        self.assertGreater(report['estimated_full_seconds'], run.LIMIT)
        self.assertEqual(read(self.out, 'live.json')['status'], 'too_long')
        with self.assertRaisesRegex(ValueError, 'clearance'):
            run.full(self.out, identity, gpu)

    def test_resume_continues_only_unfinished_work(self):
        self.prepare()
        self.job.side_effect = [data('014', 1599500, 4), KeyboardInterrupt]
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
        self.job.side_effect = data
        run.full(self.out, self.identity, None, resume=True)
        self.assertEqual(first.read_bytes(), snapshot)
        self.assertEqual(self.job.call_count, 1)
        self.assertEqual(self.job.call_args.args[:3], ('014', 1599600, 4))
        summary = read(self.out)
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(summary['timing']['worlds'], 8)
        self.assertAlmostEqual(summary['timing']['fit_seconds'], .06)
        self.assertEqual(summary['timing']['phase_seconds']['vision'], .18)
        self.assertEqual(summary['model_digest'], partial['model_digest'])
        self.assertEqual(read(self.out, 'model.json')['seed'], 1599500)
        self.assertEqual(read(self.out, 'live.json')['totals'], summary['totals'])
        first.write_bytes(b'partial write')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            run.full(self.out, self.identity, None, resume=True)

    def test_denominators_fixed_for_every_column(self):
        self.prepare()
        r, t = data('014', 1599600, 4)
        g, a = replay.COLUMNS[0].split('/')
        r['totals'][g][a]['n'] += 1
        self.job.side_effect = [data('014', 1599500, 4), (r, t)]
        with self.assertRaisesRegex(ValueError, 'Denominators'):
            run.full(self.out, self.identity, None)
        self.assertEqual(read(self.out)['completed'], 1)
        self.assertFalse((self.out/'block-0001.gz').exists())

    def test_cpu_replay_and_first_model(self):
        summary = self.complete()
        model = read(self.out, 'model.json')
        with patch('patrol_verify.block', side_effect=data) as job:
            replay.verify(summary, [0, 1], model=model)
            self.assertEqual([c.args for c in job.call_args_list],
                             [('014', 1599500, 4), ('014', 1599600, 4)])
            model['weights'][0][0] += 1e-5
            with self.assertRaisesRegex(ValueError, 'Published model'):
                replay.verify(summary, [0], model=model)
            summary['model_digest'] = run.fingerprint(model)
            replay.verify(summary, [0], model=model)
            model['camera'][1] = 1
            summary['model_digest'] = run.fingerprint(model)
            with self.assertRaisesRegex(ValueError, 'CPU-trained model'):
                replay.verify(summary, [0], model=model)

    def test_cli_reads_adjacent_model_even_if_skipping_first_block(self):
        self.complete()
        args = ['patrol_verify.py', '--summary', str(self.out/'summary.json'),
                '--indices', '1']
        with patch('sys.argv', args), patch('patrol_verify.block', side_effect=data) as job:
            replay.main()
            job.assert_called_once_with('014', 1599600, 4)
            job.reset_mock()
            write(self.out/'model.json', {'seed': 0})
            with patch('sys.stderr', StringIO()), self.assertRaises(SystemExit):
                replay.main()
            job.assert_not_called()

    def test_checkpoint_publication_budgets_include_model(self):
        from night_run import PUBLIC

        payload = dict(large='x'*(PUBLIC//3))
        run.publish(self.out, 'smoke.json', payload)
        run.export_model(self.out, payload)
        with self.assertRaisesRegex(ValueError, 'size limit'):
            run.publish(self.out, 'summary.json', payload)

    def test_replay_rechecks_unsampled_scores_and_paired_statistics(self):
        summary = self.complete()
        key = next(iter(summary['paired']))
        with patch('patrol_verify.block') as job:
            for field in ('wins', 'ties', 'gain', 'se', 'blocks'):
                bad = deepcopy(summary)
                bad['paired'][key][field] += 1
                with self.assertRaises(ValueError):
                    replay.verify(bad, [1])
            for bad in (dict(summary, paired={}), dict(summary, rates={}),
                        dict(summary, score_columns=[]), dict(summary, digest='0'*64)):
                with self.assertRaises(ValueError):
                    replay.verify(bad, [1])
            summary['block_scores'][0][0] += 1
            with self.assertRaisesRegex(ValueError, 'Block sum'):
                replay.verify(summary, [1])
            job.assert_not_called()

    def test_cpu_replay_tolerance_is_per_cell(self):
        summary = self.complete()
        g, a = replay.COLUMNS[0].split('/')
        n = summary['block_denominators'][0][0]
        for extra in (0, 1):
            rec, phases = data('014', 1599500, 4)
            rec['scores'][0] += n//100 + extra
            rec['totals'][g][a]['correct'] = rec['scores'][0]
            with patch('patrol_verify.block', return_value=(rec, phases)):
                if extra:
                    with self.assertRaisesRegex(ValueError, 'exceeds 1 pp'):
                        replay.verify(summary, [0])
                else:
                    replay.verify(summary, [0])


if __name__ == '__main__':
    unittest.main()
