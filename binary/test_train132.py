"""132. Exercise run ordering and interruption logic without opening final worlds."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import math
import unittest
from unittest.mock import Mock, patch

import numpy as np

import test_assess132
import test_cross132
import train132 as t


class Column:
    """CPU stand-in for the tensor transport in checkpoint tests."""
    def __init__(self, data):
        self.data = data.copy()

    def numpy(self):
        return self.data


class Runner(unittest.TestCase):
    def job(self):
        job = Mock(resume=False, commit='1'*40)
        job.due.return_value = False
        job.remaining.return_value = 30000
        return job

    def test_projection_and_size(self):
        a = t.settings()
        self.assertEqual(len(a['arms']), 54)
        self.assertEqual(len(a['weight_seeds'])*a['worlds_per_fit'], 2_621_440)
        self.assertEqual(a['worlds_per_test'], 16384)
        timing = dict(update_s=.1, validation_s=2., smoke=.5, stress=1.)
        self.assertEqual(t.projection(timing), math.ceil(1.3*(40960*.1+40*2+1024)+600))
        for key in timing:
            for bad in (0., -1., math.nan, math.inf):
                with self.assertRaises(ValueError):
                    t.projection({**timing, key: bad})

    def test_no_training_after_bad_preflight(self):
        job = self.job()
        job.remaining.return_value = 1
        with (patch.object(t.frozen131, 'parity', return_value={}),
              patch.object(t, 'benchmark', return_value=dict(update_s=1., validation_s=1.,
                                                           smoke=1., stress=1.)),
              patch.object(t.m, 'fit') as fit, self.assertRaises(TimeoutError)):
            t.run(job)
        fit.assert_not_called()
        job.save.assert_not_called()
        with patch.object(t.m, 'signature', return_value='changed'), self.assertRaises(ValueError):
            t.run(job)

    def test_fit_five_then_verify_all_before_testing(self):
        job = self.job()
        events = []
        def fit(job, report, name, active):
            self.assertIsNone(active)
            events.append('fit '+name)
            report['training'][name] = dict(sha256=name)
        def restore(job, name, row):
            events.append('verify '+name)
            return name
        with (patch.object(t, 'smoke'), patch.object(t.m.old, 'cleanup'),
              patch.object(t.m, 'fit', side_effect=fit),
              patch.object(t.m, 'restore', side_effect=restore), patch.object(t.m, 'Predict'),
              patch.object(t, 'evaluate', side_effect=lambda *args: events.append('test'))):
            t.run(job)
        self.assertEqual(events, [a+n for a in ('fit ', 'verify ') for n in t.audit.SEEDS]+['test'])

    def test_reject_changed_resume(self):
        job = self.job()
        job.resume = True
        job.load.return_value = dict(report=dict(settings={'wrong': True}))
        with self.assertRaises(ValueError):
            t.run(job)
        with self.assertRaises(ValueError):
            t.unpack(dict(split='transfer', hashes=['1'*64]), 'familiar')
        with self.assertRaises(ValueError):
            t.unpack(dict(split='transfer', hashes=['1'*64], columns={}), 'transfer')

    def test_eval_checkpoint_and_resume(self):
        job = self.job()
        job.due.return_value = True
        job.check.side_effect = [None, KeyboardInterrupt()]
        saved = []
        job.save.side_effect = lambda s: saved.append(deepcopy(s))
        records = []
        def batch(split, i, table, predict):
            records.append((split, i))
            return test_assess132.batch(4), sha256(bytes([i])).hexdigest()
        with (patch.object(t.audit, 'BATCHES', 2), patch.object(t.audit, 'BATCH', 4),
              patch.object(t, 'batch', side_effect=batch),
              patch.object(t.m, 'torch', Mock(from_numpy=Column))):
            with self.assertRaises(KeyboardInterrupt):
                t.evaluate(job, dict(timing={}, test={}), None, None, None)
            job.check.side_effect = None
            resume = saved[-1]
            t.evaluate(job, resume['report'], resume['progress'], None, None)
        self.assertEqual(records, [('familiar', 0), ('familiar', 1), ('transfer', 0), ('transfer', 1)])
        result = job.finish.call_args.args[0]
        self.assertTrue(result['decision']['passed'])
        expected = sha256(b''.join(sha256(bytes([i])).digest() for i in range(2))).hexdigest()
        self.assertEqual(result['test']['familiar']['digest'], expected)
        self.assertLess(len(json.dumps(result, allow_nan=False)), t.limits.MAX_JSON)

    def test_real_batch_practice_only(self):
        table = t.bridge131.load_table()
        rows = []
        for i in range(2):
            with patch.object(t.audit, 'BATCH', 4):
                row, digest = t.batch('stress', i, table, test_cross132.predict)
            self.assertEqual(len(digest), 64)
            rows.append(row)
        result = t.audit.summarize(rows, 8)
        self.assertEqual(result['worlds'], 8)
        self.assertNotIn('global', result['groups'])
        self.assertEqual(len(result['matrix']), 7)
        with self.assertRaises(ValueError):
            t.batch('train', 0, table, test_cross132.predict)

    @unittest.skipIf(t.m.torch is None, 'Requires PyTorch')
    def test_real_checkpoint_restricted_reload(self):
        torch = t.m.torch
        rows = [test_assess132.batch(32) for i in range(2)]
        for row in rows:
            row['errors'] = row['errors'].astype(np.int64)
        progress = dict(split='smoke', **t.pack(rows, ['a'*64, 'b'*64]))
        f = BytesIO()
        torch.save(dict(settings=t.settings(), progress=progress, score=t.audit.summarize(rows, 64)), f)
        f.seek(0)
        state = torch.load(f, map_location='cpu', weights_only=True)
        self.assertEqual(state['settings'], t.settings())
        recovered, hashes = t.unpack(state['progress'], 'smoke')
        self.assertEqual(hashes, ['a'*64, 'b'*64])
        self.assertEqual(t.audit.summarize(recovered, 64), state['score'])
