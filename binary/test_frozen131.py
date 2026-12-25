"""131. Test the local export contract and 129 policy equivalence on practice data."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import frozen131 as f


torch = f.net.torch


class Exports(unittest.TestCase):
    def setUp(self):
        root = Path('runs')
        if root.is_symlink():
            raise ValueError('Expected project-local runs directory')
        root.mkdir(exist_ok=True)
        parent = Path(self.enterContext(TemporaryDirectory(dir=root)))
        self.run = json.loads(f.SUMMARY.read_bytes())
        self.enterContext(patch.object(f, 'INPUT', parent))
        self.enterContext(patch.object(f, 'SUMMARY', parent/'summary.json'))
        f.SUMMARY.write_text(json.dumps(self.run))

    def fixture(self, name='ranker', data=b'export'):
        path = f.INPUT/(name+'.pt')
        path.write_bytes(data)
        self.run['training'][name].update(bytes=len(data), sha256=sha256(data).hexdigest())
        f.SUMMARY.write_text(json.dumps(self.run))
        return path

    def test_pinned_summary(self):
        decoder, ranker = (f._identity(n) for n in f.NAMES)
        self.assertEqual((decoder['step'], ranker['step']), (8192, 24576))
        self.assertEqual((decoder['bytes'], ranker['bytes']), (157551481, 26322753))
        self.assertEqual(decoder['sha256'], ranker['decoder_sha256'])
        self.assertIsNone(decoder['decoder_sha256'])
        self.assertEqual(decoder['sha256'],
                         '4d41ff4bbe11d27c823e9818dd7319fef7e9285fa35620c5f053855e2b54df2b')
        self.assertEqual(ranker['sha256'],
                         '6406901d11c25ba6fbf3c557086051ebaaa64b85d39a0b5e97d0102655b9446a')
        with self.assertRaises(ValueError):
            f.verify('../decoder')

    def test_incomplete_or_changed_run(self):
        self.fixture()
        for change in ({'status': 'stopped'}, {'commit': '0'*40}, {'settings': {}}):
            f.SUMMARY.write_text(json.dumps({**self.run, **change}))
            with self.assertRaises(ValueError):
                f.verify('ranker')
        self.run['training']['decoder']['updates'] -= 1
        f.SUMMARY.write_text(json.dumps(self.run))
        with self.assertRaises(ValueError):
            f.verify('ranker')

    def test_bytes_before_deserialization(self):
        path = self.fixture()
        self.assertEqual(f.verify('ranker')['sha256'], sha256(b'export').hexdigest())
        with patch.object(f.net, 'torch', Mock()) as fake:
            for damaged in (b'changed length', b'broken'):
                path.write_bytes(damaged)
                with self.assertRaises(ValueError):
                    f.load('ranker', 'cpu')
            fake.load.assert_not_called()

    def test_reject_symlink(self):
        path = self.fixture()
        saved = path.rename(path.with_suffix('.saved'))
        path.symlink_to(saved.name)
        with self.assertRaises(ValueError):
            f.verify('ranker')

    def test_internal_identity_and_dependency(self):
        self.fixture()
        item = dict(name='ranker', step=24576, commit=f.COMMIT, weights={},
                    decoder_sha256=self.run['training']['decoder']['sha256'])
        with patch.object(f.net, 'torch', Mock()) as fake:
            for key, value in (('name', 'decoder'), ('step', 24575), ('commit', '0'*40),
                               ('decoder_sha256', None), ('decoder_sha256', '0'*64)):
                fake.load.return_value = {**item, key: value}
                with self.assertRaisesRegex(ValueError, 'identity'):
                    f.load('ranker', 'cpu')
                self.assertEqual(fake.load.call_args.kwargs,
                                 dict(map_location='cpu', weights_only=True))

    @unittest.skipIf(torch is None, 'Requires PyTorch')
    def test_strict_frozen_roundtrip(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        build = f.net.build
        tiny = build('decoder', tiny=True)
        count = sum(p.numel() for p in tiny.parameters())
        self.enterContext(patch.object(f.net, 'parameters', return_value=count))
        self.enterContext(patch.object(f.net, 'build', side_effect=lambda n: build(n, tiny=True)))
        self.run['settings'] = f.train.settings()
        weights = tiny.state_dict()
        def export():
            buf = BytesIO()
            torch.save(dict(name='decoder', step=8192, commit=f.COMMIT, weights=weights,
                            decoder_sha256=None), buf)
            self.fixture('decoder', buf.getvalue())
        export()
        restored = f.load('decoder', 'cpu')
        self.assertFalse(restored.training or any(p.requires_grad for p in restored.parameters()))
        for k, x in restored.state_dict().items():
            self.assertTrue(torch.equal(x, weights[k]))
        weights.pop('readout.bias')
        export()
        with self.assertRaises(RuntimeError):
            f.load('decoder', 'cpu')

    @unittest.skipIf(torch is None, 'Requires PyTorch')
    def test_tiny_cpu_matches_129(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.default_generator.manual_seed(131041)
        ex = f.exp
        decoder, ranker = (f.net.build(n, tiny=True).eval() for n in f.NAMES)
        with patch.object(f, 'load', side_effect=[decoder, ranker]):
            predict = f.Predict('cpu')
        episode = ex.world.episode('stress', 19, 2)
        ev, truth = ex.calibrate(episode, 'cpu')
        features, boards, bits, controls = ex.propose(decoder, ev, 'stress', 19)
        winner = ex.select(ranker, features, controls)[:, ex.POLICIES.index('learned')]
        known, positive = ev.known.numpy(), ev.positive.numpy()
        prior = predict.decode(known, positive)
        np.testing.assert_array_equal(prior, features[:, 0, ..., 4:6].numpy())
        menu, commands, _ = ex.menu.make_np(known, prior, 'stress', 19)
        np.testing.assert_array_equal(menu, boards.numpy())
        np.testing.assert_array_equal(commands, bits.numpy())
        chosen = predict.rank(known, positive, prior, menu, commands)
        np.testing.assert_array_equal(chosen, winner.numpy())
        row = torch.arange(len(known))
        actual, combined = ex.answer(decoder, ev, truth, boards[row, winner][:, None],
                                     bits[row, winner][:, None])
        mask = combined[:, 0].numpy()
        predicted = predict.complete(mask, mask & truth.numpy())
        np.testing.assert_array_equal(predicted, actual[:, 0].numpy())
        with self.assertRaises(ValueError):
            predict.rank(known, positive, prior, menu[:, :31], commands[:, :31])
        with self.assertRaises(ValueError):
            predict.decode(known, ~known)


if __name__ == '__main__':
    unittest.main()
