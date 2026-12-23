"""Test only the new suite's profile, review, locking and recovery."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from glide_verify import _read
from night_store import RUNS
from free_experiment import SUITE, references
from study_suite import Suite
import study_runner as runner
import study_review as review


class Protocol(unittest.TestCase):
    def setUp(self):
        RUNS.mkdir(exist_ok=True)
        self.out = Path(self.enterContext(TemporaryDirectory(dir=RUNS)))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch('study_runner.arm'))

    def start(self):
        self.identity, _ = runner.environment(SUITE, SUITE.settings('054', 'pilot'), None)
        runner.smoke(SUITE, self.out, self.identity, None, runner.clock())

    def finish(self):
        self.start()
        runner.full(SUITE, self.out, self.identity, None)
        return tuple(_read(self.out/(k+'.json')) for k in ('summary', 'smoke', 'model'))

    def test_sources_counts_and_seeds(self):
        self.assertEqual(json.loads(SUITE.reference.read_text()), references())
        self.assertNotIn('pend_paths.json', SUITE.sources)
        self.assertEqual(SUITE.studies, tuple(f'{i:03d}' for i in range(54,59)))
        used = set()
        for study in SUITE.studies:
            a, b = (SUITE.settings(study, profile) for profile in ('pilot','overnight'))
            self.assertEqual((b['machines'], b['blocks'], b['device']), (16 if study in ('057','058') else 64,16,'cuda'))
            self.assertGreater(SUITE.costs(study), 625)
            self.assertIn(review.peer_sample(study), range(1,16))
            seeds = [cfg['base']+j*cfg['stride'] for cfg in (a,b) for j in range(cfg['blocks'])]
            seeds += [a['timing_base'], b['timing_base'], b['smoke_base']]
            self.assertGreater(min(seeds), 10_000_000)
            self.assertTrue(used.isdisjoint(seeds))
            self.assertEqual(len(set(seeds)), len(seeds))
            used.update(seeds)
        for s in ('053','059'):
            with self.assertRaises(ValueError):
                SUITE.settings(s, 'pilot')

    def test_gpu_lock(self):
        argv = ['free_experiment.py','--study','054','--profile','overnight','--stage','smoke',
                '--commit','a'*40,'--out',str(self.out)]
        with patch('sys.argv', argv), patch('study_runner.signal'), patch('study_runner.environment') as env, \
                patch('study_runner.lock', side_effect=RuntimeError('busy')) as lock, \
                self.assertRaisesRegex(RuntimeError, 'busy'):
            runner.main(SUITE)
        lock.assert_called_once_with(self.out, RUNS/'.night-gpu.lock')
        env.assert_not_called()

    def test_interruption_and_resume(self):
        self.start()
        real = Suite.block
        def stop(obj, study, base, *args, **kwargs):
            if base == self.identity['settings']['base']+100:
                raise TimeoutError('test')
            return real(obj, study, base, *args, **kwargs)
        with patch.object(Suite, 'block', stop), self.assertRaises(TimeoutError):
            runner.full(SUITE, self.out, self.identity, None)
        summary = _read(self.out/'summary.json')
        self.assertEqual((summary['completed'], summary['status']), (1,'stopped'))
        with self.assertRaises(FileExistsError):
            runner.full(SUITE, self.out, self.identity, None)
        with self.assertRaises(ValueError):
            runner.full(SUITE, self.out, dict(self.identity, suite_code='wrong'), None, resume=True)
        with patch.object(Suite, 'block', wraps=SUITE.block) as job:
            runner.full(SUITE, self.out, self.identity, None, resume=True)
            self.assertEqual(job.call_count, 1)
        self.assertEqual(_read(self.out/'summary.json')['block_scores'][0], summary['block_scores'][0])

    def test_independent_sample_only(self):
        summary, smoke, model = self.finish()
        for peer in (False, True):
            with patch.object(Suite, 'block', wraps=SUITE.block) as replay:
                info = review.verify(SUITE, self.out, study='054', peer=peer)
                self.assertEqual((replay.call_count, info['index'], info['max_count_error']),
                                 (1, int(peer), 0))
        with self.assertRaises(ValueError):
            review.verify(SUITE, self.out, study='056')
        with self.assertRaises(ValueError):
            review.validate(SUITE, summary, smoke, model, commit='a'*40)
        for edit in [dict(smoke, status='too_long'), dict(smoke, parity_comparisons=0)]:
            with self.assertRaises(ValueError):
                review.validate(SUITE, summary, edit, model)
        with self.assertRaises(ValueError):
            review.validate(SUITE, summary, smoke, dict(model, changed=True))
        for field in ('block_scores','timing','rates','paired','completed','denominators'):
            bad = deepcopy(summary)
            if field == 'block_scores':
                bad[field][1][0] += 1
            elif field == 'timing':
                bad[field]['compute_seconds'] += .5
            elif field == 'completed':
                bad[field] = 1
            elif field == 'denominators':
                bad[field][0] += 1
            else:
                bad[field] = {}
            with self.assertRaises(ValueError):
                review.validate(SUITE, bad, smoke, model)

    def test_gpu_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        base = SUITE.settings('054','pilot')['smoke_base']
        gpu = SUITE.block('054', base, 16, torch, True)
        cpu = SUITE.block('054', base, 16)
        for key in ('fixture','scores','model','comparisons'):
            self.assertEqual(gpu[key], cpu[key])


if __name__ == '__main__':
    unittest.main()
