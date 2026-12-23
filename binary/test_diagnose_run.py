"""Check 013 run, pause, recovery and public replay using synthetic counts."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import diagnose_run as run
import diagnose_verify as replay
from glide_experiment import fixture
from night_store import write


def data(base, n, torch=None, verify=False, guard=lambda: None):
    """The fixed 32-world smoke fixture is real. Other data are small test records."""
    guard()
    core = fixture(base, n) if base == 1499800 else dict(seed=base)
    scores, totals = [], {}
    for i, column in enumerate(replay.COLUMNS):
        group, arm = column.split('/')
        size = 200 + len(group)
        correct = (i*13 + 11*(base//100)) % 100 + 30
        scores.append(correct)
        totals.setdefault(group, {})[arm] = dict(correct=correct, n=size)
    return (dict(base=base, per_condition=n, comparisons=n*run.COMPARISONS,
                 core=core, scores=scores, totals=totals,
                 model=dict(seed=base, weights=[[0., 1.]], camera=[1, 0, 0])),
            dict(fit_vision=.02, fit_motion=.01, diagnosis=.09,
                 forecast=.01, planning=.04, control_other=.005))


def read(out, name='summary.json'):
    return json.loads((out/name).read_text())


class RunTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        run.RUNS.mkdir(exist_ok=True)
        tmp = self.enterContext(TemporaryDirectory(dir=run.RUNS))
        self.out = Path(tmp)
        self.identity = dict(settings=run.settings('pilot'))
        self.enterContext(patch('diagnose_run.arm'))
        self.job = self.enterContext(patch('diagnose_run.block', side_effect=data))

    def prepare(self):
        return run.smoke(self.out, self.identity, None, run.clock())

    def complete(self):
        self.prepare()
        run.full(self.out, self.identity, None)
        return read(self.out)

    def test_seed_ranges_and_limits(self):
        cfg = run.settings('overnight')
        self.assertEqual((run.LIMIT, run.WATCHDOG, run.CAP), (28800, 1500, 2**31))
        self.assertEqual((cfg['study'], cfg['device'], cfg['training_device']), ('013', 'cuda', 'cpu'))
        self.assertEqual((cfg['blocks'], cfg['machines'], cfg['stride']), (32, 64, 100))
        self.assertEqual(cfg['base'], 1_500_000)
        self.assertLess(cfg['blocks']*run.CHECKPOINT_SIZE, 19_000_000_000)
        with self.assertRaisesRegex(ValueError, 'device'):
            run.smoke(self.out, dict(settings=cfg), None, run.clock())
        with patch('night_run.revision', return_value='a'*40), self.assertRaisesRegex(
                ValueError, 'reviewed code commit'):
            run.environment(cfg, 'b'*40)
        with patch('diagnose_run._env', return_value=(
                dict(versions=dict(device='unrelated GPU')), Mock())), self.assertRaisesRegex(
                ValueError, '4090'):
            run.environment(cfg, 'a'*40)
        self.job.assert_not_called()

    def test_smoke_checks_parity_and_projection(self):
        with patch('diagnose_run.time.perf_counter', side_effect=[1, 3]):
            smoke = self.prepare()
        self.assertEqual((smoke['parity_comparisons'], smoke['cuda_cpu_comparisons']),
                         (3_860_000, 0))
        self.assertEqual(smoke['estimated_full_seconds'], run.estimate(2, 2))
        self.assertEqual(self.job.call_args_list[0].args[:4], (1499800, 32, None, True))
        self.assertEqual(self.job.call_args_list[1].args[:4], (1499400, 32, None, False))
        self.assertFalse((self.out/'model.json').exists())
        plan = run.restore(self.out/'plan.gz')
        plan['smoke']['parity_comparisons'] -= 1
        write(self.out/'smoke.json', plan['smoke'])
        run.checkpoint(self.out/'plan.gz', plan)
        with self.assertRaisesRegex(ValueError, 'parity'):
            run.full(self.out, self.identity, None)

    def test_reject_partial_comparison_before_timing(self):
        record, times = data(1499800, 32)
        record['comparisons'] -= 1
        self.job.side_effect = [(record, times)]
        with self.assertRaisesRegex(AssertionError, 'CPU reference'):
            self.prepare()
        self.assertEqual(read(self.out, 'live.json')['status'], 'failed')
        self.assertFalse((self.out/'plan.gz').exists())

    def test_overnight_timing_refuses_over_budget(self):
        gpu = Mock()
        gpu.cuda.max_memory_reserved.return_value = 0
        identity = dict(settings=run.settings('overnight'))
        with patch('diagnose_run.time.perf_counter', side_effect=[10, 3010]), \
                self.assertRaisesRegex(TimeoutError, 'eight-hour'):
            run.smoke(self.out, identity, gpu, run.clock())
        self.assertEqual(self.job.call_args_list[1].args[:4], (1499900, 64, gpu, False))
        report = read(self.out, 'smoke.json')
        self.assertEqual(report['cuda_cpu_comparisons'], 3_860_000)
        self.assertGreater(report['estimated_full_seconds'], run.LIMIT)
        self.assertEqual(read(self.out, 'live.json')['status'], 'too_long')
        with self.assertRaisesRegex(ValueError, 'clearance'):
            run.full(self.out, identity, gpu)

    def test_resume_continues_only_unfinished_work(self):
        self.prepare()
        self.job.side_effect = [data(1499500, 32), KeyboardInterrupt]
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
        self.assertEqual(self.job.call_args.args[:2], (1499600, 32))
        summary = read(self.out)
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(summary['timing']['worlds'], 64)
        self.assertAlmostEqual(summary['timing']['fit_seconds'], .06)
        self.assertEqual(summary['timing']['phase_seconds']['diagnosis'], .18)
        self.assertEqual(summary['model_digest'], partial['model_digest'])
        self.assertEqual(read(self.out, 'model.json')['seed'], 1499500)
        self.assertEqual(read(self.out, 'live.json')['totals'], summary['totals'])
        first.write_bytes(b'partial write')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            run.full(self.out, self.identity, None, resume=True)

    def test_denominators_fixed_for_every_column(self):
        self.prepare()
        r, t = data(1499600, 32)
        g, a = replay.COLUMNS[0].split('/')
        r['totals'][g][a]['n'] += 1
        self.job.side_effect = [data(1499500, 32), (r, t)]
        with self.assertRaisesRegex(ValueError, 'Denominators'):
            run.full(self.out, self.identity, None)
        self.assertEqual(read(self.out)['completed'], 1)
        self.assertFalse((self.out/'block-0001.gz').exists())

    def test_cpu_replay_and_first_model(self):
        summary = self.complete()
        model = read(self.out, 'model.json')
        with patch('diagnose_verify.block', side_effect=data) as job:
            replay.verify(summary, [0, 1], model=model)
            self.assertEqual([c.args for c in job.call_args_list], [(1499500, 32), (1499600, 32)])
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
        args = ['diagnose_verify.py', '--summary', str(self.out/'summary.json'),
                '--indices', '1']
        with patch('sys.argv', args), patch('diagnose_verify.block', side_effect=data) as job:
            replay.main()
            job.assert_called_once_with(1499600, 32)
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
        with patch('diagnose_verify.block') as job:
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
            rec, phases = data(1499500, 32)
            rec['scores'][0] += n//100 + extra
            rec['totals'][g][a]['correct'] = rec['scores'][0]
            with patch('diagnose_verify.block', return_value=(rec, phases)):
                if extra:
                    with self.assertRaisesRegex(ValueError, 'exceeds 1 pp'):
                        replay.verify(summary, [0])
                else:
                    replay.verify(summary, [0])


if __name__ == '__main__':
    unittest.main()
