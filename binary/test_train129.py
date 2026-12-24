"""129. Protocol and checkpoint checks with practice data only."""
from copy import deepcopy
from io import BytesIO
import json
import math
import unittest
from unittest.mock import Mock, patch

import numpy as np

import train129 as tr


torch, audit = tr.torch, tr.audit


def fixture(n):
    rows = {}
    for i, arm in enumerate(audit.POLICIES):
        row = {k: np.zeros(n) for k in audit.BOUNDS}
        row['errors'][:] = 100+2*i
        row['new_links'][:] = 144
        rows[arm] = row
    return rows


class Schedule(unittest.TestCase):
    def test_size_and_schedule(self):
        self.assertEqual(tr.world.signature(), tr.SIGNATURE)
        self.assertEqual(tr.settings()['counterfactual_boards'], 12_582_912)
        for k in tr.net.NAMES:
            self.assertAlmostEqual(tr.rate(k, tr.WARM[k]-1), tr.PEAK[k])
            self.assertAlmostEqual(tr.rate(k, tr.STEPS[k]-1), tr.PEAK[k]/10)
            with self.assertRaises(ValueError):
                tr.rate(k, tr.STEPS[k])
        timing = {k: dict(seconds_per_update=.5, seconds_per_validation=1.) for k in tr.net.NAMES}
        timing['seconds_per_test_batch'] = .25
        self.assertEqual(tr.projection(timing), math.ceil(1.3*(16384+20+512)+600))
        for t in (np.nan, 0, -1):
            timing['seconds_per_test_batch'] = t
            with self.assertRaises(ValueError):
                tr.projection(timing)

    def test_decision_includes_ties_and_separate_fixed_axis_diagnostic(self):
        row = fixture(8)
        row['vertical']['errors'][:] = 90
        row['variance']['errors'] += np.arange(8)*2
        s = audit.summarize([row], 8)
        self.assertEqual(s['paired']['variance']['wins'], 8)
        self.assertAlmostEqual(s['paired']['variance']['se'], np.std(2*np.arange(8), ddof=1)/np.sqrt(8))
        with self.assertRaises(ValueError):
            audit.decision({k: s for k in audit.FINAL})
        with patch.object(audit, 'BATCH', 8), patch.object(audit, 'BATCHES', 1):
            good = audit.decision(dict(familiar=s, transfer=s))
            self.assertTrue(good['passed'])
            self.assertFalse(good['beats_fixed_axes'])
            row['variance']['errors'][:] = 100
            tie = audit.summarize([row], 8)
            self.assertEqual(tie['paired']['variance']['ties'], 8)
            self.assertFalse(audit.decision(dict(familiar=s, transfer=tie))['passed'])
            json.dumps(tie, allow_nan=False)

    def test_invalid_measurements(self):
        for k, bad in [('errors', np.nan), ('path', 1), ('motion', -.01), ('new_links', 143),
                       ('errors', 1.1), ('links', 1.1), ('last', 550)]:
            row = fixture(8)
            row['learned'][k][1] = bad
            with self.assertRaises(ValueError):
                audit.summarize([row], 8)
        row = fixture(8)
        del row['count']
        with self.assertRaises(ValueError):
            audit.summarize([row], 8)

    def test_optional_gpu_samples(self):
        row = {}
        fake = Mock()
        fake.cuda.utilization.side_effect = [60, 100, ImportError('no telemetry')]
        with patch.object(tr, 'torch', fake):
            for _ in range(4):
                tr.sample_gpu(row)
        self.assertEqual(row['gpu_utilization_pct'], dict(samples=2, mean=80., max=100., unavailable=True))
        self.assertEqual(fake.cuda.utilization.call_count, 3)

    def test_eval_resume_does_not_repeat_saved_batches(self):
        job = Mock()
        job.due.return_value = True
        calls, saved = [], []
        job.save.side_effect = lambda state: saved.append(deepcopy(state))
        def batch(decoder, ranker, split, index, n, device):
            if len(calls) == 1 and not saved:
                self.fail('Expected a checkpoint')
            calls.append((split, index))
            return fixture(n)
        with (patch.object(audit, 'BATCHES', 2), patch.object(audit, 'BATCH', 4),
              patch.object(tr.exp, 'evaluate', side_effect=batch)):
            job.check.side_effect = [None, KeyboardInterrupt()]
            with self.assertRaises(KeyboardInterrupt):
                tr.evaluate(job, dict(test={}), {}, None, None)
            job.check.side_effect = None
            state = saved[-1]
            tr.evaluate(job, state['report'], state, None, None)
        self.assertEqual(calls, [('familiar', 0), ('familiar', 1), ('transfer', 0), ('transfer', 1)])
        self.assertTrue(job.finish.call_args.args[0]['decision']['passed'])

    def test_smoke_stops_if_over_budget(self):
        job = Mock()
        job.remaining.return_value = 10
        timing = dict(seconds_per_update=.25, seconds_per_validation=.2)
        with (patch.object(tr.net, 'parity', return_value={}),
              patch.object(tr.exp.physics, 'parity', return_value={}),
              patch.object(tr.exp.menu, 'parity', return_value={}),
              patch.object(tr.exp, 'parity', return_value={}),
              patch.object(tr, 'benchmark', return_value=(None, timing)),
              patch.object(tr, 'cleanup'), patch.object(tr.exp, 'evaluate', return_value=fixture(audit.BATCH)),
              self.assertRaises(TimeoutError)):
            tr.smoke(job, {})
        job.save.assert_not_called()

    def test_mismatched_resume(self):
        job = Mock(resume=True)
        job.load.return_value = dict(report=dict(settings={}, projected_s=10))
        with self.assertRaises(ValueError):
            tr.run(job)


@unittest.skipIf(torch is None, 'Requires PyTorch')
class Optimizer(unittest.TestCase):
    def test_tiny_updates_and_tensor_only_resume(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(129991)
            decoder = tr.net.build('decoder', tiny=True).eval()
            for name in tr.net.NAMES:
                model = tr.net.build(name, tiny=True)
                opt = tr.optimizer(model, False)
                x, target = tr.example(name, 'smoke', 97, decoder, 'cpu', 2)
                before = model.stem.weight.detach().clone()
                tr.update(model, opt, name, 0, x, target)
                self.assertFalse(torch.equal(before, model.stem.weight))
                f = BytesIO()
                torch.save(dict(weights=model.state_dict(), optimizer=opt.state_dict()), f)
                f.seek(0)
                saved = torch.load(f, map_location='cpu', weights_only=True)
                other = tr.net.build(name, tiny=True)
                other.load_state_dict(saved['weights'])
                restored = tr.optimizer(other, False)
                restored.load_state_dict(saved['optimizer'])
                a = tr.update(model, opt, name, 1, x, target)
                b = tr.update(other, restored, name, 1, x, target)
                self.assertEqual(a, b)
                for first, second in zip(model.parameters(), other.parameters(), strict=True):
                    torch.testing.assert_close(first, second, rtol=0., atol=0.)
