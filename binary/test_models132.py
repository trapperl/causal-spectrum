"""132. Practice-only data identity, sealed exports and optimizer replay."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import models132 as m
import study130
import train132


torch = m.torch


class Schedule(unittest.TestCase):
    def test_independent_starts_shared_examples(self):
        self.assertEqual(len(set(m.SEEDS.values())), 5)
        self.assertEqual(m.PARAMETERS, 39_381_122)
        self.assertEqual(m.STEPS*m.BATCH, 524_288)
        self.assertEqual(m.signature(), train132.SIGNATURE)
        self.assertEqual(len(set(m.ROOTS.values())), 6)
        previous = {*m.world.SEEDS.values(), *study130.ROOTS.values(), *m.bridge131.ROOTS.values()}
        self.assertFalse(previous.intersection(m.ROOTS.values()))
        for split in ('smoke', 'stress'):
            expected = m.episode(split, 1, 5)
            with patch.dict(m.world.SEEDS, {split: m.ROOTS[split]}):
                e = m.world.episode(split, 1, 5)
            for k in vars(e):
                np.testing.assert_array_equal(getattr(e, k), getattr(expected, k))

    def test_no_final_data_in_training_or_validation(self):
        with patch.object(m, 'episode', side_effect=AssertionError('Unexpected draw')):
            for split in ('stress', 'familiar', 'transfer'):
                with self.assertRaises(ValueError):
                    m.update(None, None, split, 0)
                with self.assertRaises(ValueError):
                    m.validate(None, split)
            with self.assertRaises(ValueError):
                m.update(None, None, 'validation', 1)

    def test_digest_and_identity_before_restore(self):
        root = Path('runs')
        if root.is_symlink():
            raise ValueError('Expected local runs')
        root.mkdir(exist_ok=True)
        job = Mock(out=Path(self.enterContext(TemporaryDirectory(dir=root))), commit='a'*40)
        data = b'practice'
        (job.out/'m3.pt').write_bytes(data)
        row = dict(updates=m.STEPS, seed=m.SEEDS['m3'], bytes=len(data), sha256=sha256(data).hexdigest())
        with patch.object(m, 'torch') as fake:
            for bad in (dict(sha256='f'*64), dict(bytes=2), dict(updates=0), dict(seed=m.SEEDS['m4'])):
                with self.assertRaises(ValueError):
                    m.read_export(job, 'm3', dict(row, **bad))
            fake.load.assert_not_called()
            fake.load.return_value = dict(m.identity(job, 'm4'), weights={})
            with self.assertRaises(ValueError):
                m.read_export(job, 'm3', row)
            self.assertEqual(fake.load.call_args.kwargs, dict(map_location='cpu', weights_only=True))


@unittest.skipIf(torch is None, 'Requires PyTorch')
class TinyDecoders(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        original = m.net.build
        tiny = original('decoder', tiny=True)
        self.enterContext(patch.object(m.net, 'build', side_effect=lambda name: original(name, tiny=True)))
        self.enterContext(patch.object(m, 'PARAMETERS', sum(p.numel() for p in tiny.parameters())))
        self.enterContext(patch.dict(m.ROOTS, train=m.ROOTS['smoke'], validation=m.ROOTS['smoke']))
        for name, value in [('STEPS', 3), ('CHECK', 1), ('VAL_BATCHES', 1), ('BATCH', 2)]:
            self.enterContext(patch.object(m, name, value))

    def job(self):
        root = Path('runs')
        if root.is_symlink():
            raise ValueError('Expected project runs')
        root.mkdir(exist_ok=True)
        job = Mock(out=Path(self.enterContext(TemporaryDirectory(dir=root))), commit='e'*40, resume=False)
        job.due.return_value = False
        def export(name, data):
            with (job.out/name).open('xb') as f:
                torch.save(data, f)
            return (job.out/name).stat().st_size
        job.export.side_effect = export
        return job

    def test_five_distinct_frozen_predictions(self):
        e = m.episode('smoke', 80, 2)
        ev, truth = m.exp.calibrate(e, 'cpu')
        models = [m.construct(name, True, 'cpu') for name in m.SEEDS]
        with self.assertRaises(ValueError):
            m.Predict(models, 'cpu')
        predict = m.Predict([d.requires_grad_(False).eval() for d in models], 'cpu')
        outputs = set()
        for i, model in enumerate(models):
            p, hard = predict(i, ev.known.numpy(), ev.positive.numpy())
            logits = m.exp._predict(model, ev.features())
            np.testing.assert_array_equal(p, torch.where(ev.known, truth.float(), logits.sigmoid()).numpy())
            np.testing.assert_array_equal(hard, torch.where(ev.known, truth, logits >= 0).numpy())
            outputs.add(p.tobytes())
        self.assertEqual(len(outputs), 5)

    def test_interrupted_fit_matches_uninterrupted(self):
        reference, actual = self.job(), self.job()
        first = dict(training={})
        m.fit(reference, first, 'm2', None, 'cpu')
        checkpoints = []
        actual.save.side_effect = lambda obj: checkpoints.append(deepcopy(obj))
        actual.check.side_effect = [None, KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            m.fit(actual, dict(training={}), 'm2', None, 'cpu')
        resume = checkpoints[-1]
        self.assertEqual(resume['current']['step'], 1)
        actual.check.side_effect = None
        actual.resume = True
        m.fit(actual, resume['report'], 'm2', resume['current'], 'cpu')
        one = first['training']['m2']
        two = resume['report']['training']['m2']
        self.assertEqual(one['curve'], two['curve'])
        a = m.restore(reference, 'm2', one, 'cpu')
        b = m.restore(actual, 'm2', two, 'cpu')
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertFalse(y.requires_grad)
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        # A second interruption after the rename must verify the existing final weights.
        m.seal(actual, 'm2', two, b)
        actual.export.assert_called_once()
        with torch.no_grad():
            next(b.parameters()).add_(1)
        with self.assertRaises(ValueError):
            m.seal(actual, 'm2', two, b)
