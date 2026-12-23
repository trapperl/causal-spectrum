"""Exercise only the new registry, sampled replay and recovery path."""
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
import trio_experiment as ex
import trio_run as run
import trio_verify as audit


class ReviewTests(unittest.TestCase):
    def setUp(self):
        RUNS.mkdir(exist_ok=True)
        self.out = Path(self.enterContext(TemporaryDirectory(dir=RUNS)))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch('trio_run.arm'))

    def prepare(self, study='039'):
        cfg = ex.settings(study, 'pilot')
        identity, _ = run.environment(cfg, None)
        run.smoke(self.out, identity, None, run.clock())
        return identity

    def finished(self, study='039'):
        run.full(self.out, self.prepare(study), None)
        return tuple(_read(self.out/(k+'.json')) for k in ('summary', 'smoke', 'model'))

    def test_profiles_and_smoke_references(self):
        self.assertEqual(json.loads(ex.REFERENCE.read_text()), {s: ex.truth(s) for s in ex.STUDIES})
        used = set()
        for s in ex.STUDIES:
            pilot, full = (ex.settings(s, p) for p in ('pilot', 'overnight'))
            self.assertEqual((full['machines'], full['blocks'], full['device']), (128, 16, 'cuda'))
            self.assertGreater(ex.costs(s), 625)
            self.assertIn(audit.peer_sample(s), range(1, 16))
            bases = [cfg['base']+j*cfg['stride'] for cfg in (pilot, full) for j in range(cfg['blocks'])]
            bases += [pilot['timing_base'], full['timing_base'], full['smoke_base']]
            self.assertEqual(len(set(bases)), len(bases))
            self.assertTrue(used.isdisjoint(bases))
            used.update(bases)
        for s in ('034', '045'):
            with self.assertRaises(ValueError):
                ex.settings(s, 'pilot')

    def test_lock_before_gpu(self):
        argv = ['trio_run.py', '--study', '040', '--profile', 'overnight', '--stage', 'smoke',
                '--commit', 'a'*40, '--out', str(self.out)]
        with patch('sys.argv', argv), patch('trio_run.signal'), patch('trio_run.environment') as env, \
                patch('trio_run.lock', side_effect=RuntimeError('busy')) as lock, \
                self.assertRaisesRegex(RuntimeError, 'busy'):
            run.main()
        lock.assert_called_once_with(self.out, RUNS/'.night-gpu.lock')
        env.assert_not_called()

    def test_resume_and_partial_report(self):
        identity = self.prepare()
        block = ex.block
        def stop(study, base, *args):
            if base == identity['settings']['base']+100:
                raise TimeoutError('test')
            return block(study, base, *args)
        with patch('trio_experiment.block', side_effect=stop), self.assertRaises(TimeoutError):
            run.full(self.out, identity, None)
        summary = _read(self.out/'summary.json')
        self.assertEqual((summary['completed'], summary['status']), (1, 'stopped'))
        with self.assertRaises(FileExistsError):
            run.full(self.out, identity, None)
        with self.assertRaises(ValueError):
            run.full(self.out, dict(identity, trio_code='changed'), None, resume=True)
        with patch('trio_experiment.block', wraps=block) as job:
            run.full(self.out, identity, None, resume=True)
            self.assertEqual(job.call_count, 1)
        self.assertEqual(_read(self.out/'summary.json')['block_scores'][0], summary['block_scores'][0])

    def test_light_review_and_failure_paths(self):
        summary, smoke, model = self.finished()
        for peer in (True, False):
            with patch('trio_experiment.block', wraps=ex.block) as replay:
                info = audit.verify(self.out, peer=peer)
                self.assertEqual((replay.call_count, info['index'], info['max_count_error']),
                                 (1, int(peer), 0))
        with self.assertRaises(ValueError):
            audit.validate(summary, smoke, model, commit='a'*40)
        for obj in [dict(smoke, status='too_long'), dict(smoke, parity_comparisons=0)]:
            with self.assertRaises(ValueError):
                audit.validate(summary, obj, model)
        with self.assertRaises(ValueError):
            audit.validate(summary, smoke, dict(model, changed=True))
        for field in ('block_scores', 'timing', 'rates', 'paired', 'completed', 'denominators'):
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
                audit.validate(bad, smoke, model)

    def test_proof_outside_sample(self):
        summary, smoke, model = self.finished('036')
        with patch('trio_experiment.block', side_effect=AssertionError('unexpected training')):
            audit.validate(summary, smoke, model)
            # Replace an unsampled certified law with x² while keeping the same rate.
            proof = next((i for i, row in enumerate(summary['proofs'][1])
                          if sum(int(x) != 0 for x in row.split()[1:13]) > 1), None)
            self.assertIsNotNone(proof)
            values = summary['proofs'][1][proof].split()
            values[1:13] = ['1']+['0']*11
            summary['proofs'][1][proof] = ' '.join(values)
            with self.assertRaises(ValueError):
                audit.validate(summary, smoke, model)

    def test_gpu_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        base = ex.settings('038', 'pilot')['smoke_base']
        gpu = ex.block('038', base, 16, torch, True)
        cpu = ex.block('038', base, 16)
        for key in ('fixture', 'scores', 'model', 'comparisons'):
            self.assertEqual(gpu[key], cpu[key])


if __name__ == '__main__':
    unittest.main()
