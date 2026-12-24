"""Check the 126 export contract without opening any real weights or score streams."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import frozen128 as frozen


net = frozen.net
torch = net.torch


class Exports(unittest.TestCase):
    def setUp(self):
        root = Path('runs')
        if root.is_symlink():
            raise ValueError('Expected project-local runs directory')
        root.mkdir(exist_ok=True)
        parent = Path(self.enterContext(TemporaryDirectory(dir=root)))
        self.enterContext(patch.object(frozen, 'INPUT', parent))
        self.path = parent/'small.pt'

    def fixture(self, data):
        self.path.write_bytes(data)
        run = json.loads(frozen.SUMMARY.read_bytes())
        run['settings'] = frozen.train.settings()
        run['training']['small'].update(bytes=len(data), sha256=sha256(data).hexdigest())
        source = self.path.with_suffix('.json')
        source.write_text(json.dumps(run))
        self.enterContext(patch.object(frozen, 'SUMMARY', source))
        return run

    def test_reference_summary(self):
        for name in ('large', 'small', 'transformer'):
            row = frozen._identity(name)
            self.assertEqual(row['name'], name)
            self.assertEqual(row['step'], 8192)
            self.assertEqual(len(bytes.fromhex(row['sha256'])), 32)
            self.assertGreater(row['bytes'], 4*row['parameters'])
        with self.assertRaises(ValueError):
            frozen.verify('../small')

    def test_verify_before_loading(self):
        run = self.fixture(b'fixture')
        self.assertEqual(frozen.verify('small')['sha256'], sha256(b'fixture').hexdigest())
        with patch.object(net, 'torch', Mock()) as fake:
            for invalid in (b'changed', b'truncated'):
                self.path.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    frozen.load('small', 'cpu')
            fake.load.assert_not_called()
        self.path.write_bytes(b'fixture')
        run['status'] = 'stopped'
        frozen.SUMMARY.write_text(json.dumps(run))
        with self.assertRaises(ValueError):
            frozen.verify('small')

    def test_no_symlink(self):
        self.fixture(b'fixture')
        saved = self.path.rename(self.path.with_suffix('.saved'))
        self.path.symlink_to(saved.name)
        with self.assertRaises(ValueError):
            frozen.verify('small')

    def test_internal_identity(self):
        self.fixture(b'fixture')
        base = dict(commit=frozen.COMMIT, name='small', step=8192, weights={})
        with patch.object(net, 'torch', Mock()) as fake:
            for key, wrong in (('commit', '0'*40), ('name', 'large'), ('step', 8191)):
                fake.load.return_value = {**base, key: wrong}
                with self.assertRaisesRegex(ValueError, 'identity'):
                    frozen.load('small', 'cpu')
                self.assertEqual(fake.load.call_args.kwargs,
                                 dict(map_location='cpu', weights_only=True))

    @unittest.skipIf(torch is None, 'Requires PyTorch')
    def test_tiny_cpu_roundtrip_and_strict_keys(self):
        model = net.tiny('small').eval()
        with torch.no_grad():
            model.readout.bias.add_(.25)
        count = sum(p.numel() for p in model.parameters())
        self.enterContext(patch.object(net, 'parameters', return_value=count))
        self.enterContext(patch.object(net, 'build', side_effect=net.tiny))
        weights = model.state_dict()
        def save_fixture():
            f = BytesIO()
            torch.save(dict(commit=frozen.COMMIT, step=8192, name='small', weights=weights), f)
            self.fixture(f.getvalue())
        save_fixture()
        restored = frozen.load('small', 'cpu')
        self.assertFalse(restored.training or any(p.requires_grad for p in restored.parameters()))
        x, _ = frozen.train.world.training('smoke', 128, 3)
        with torch.no_grad():
            expected = model(torch.from_numpy(x).float()).sigmoid().numpy()
        np.testing.assert_array_equal(frozen.infer(restored, x, 'cpu'), expected)
        weights.pop('readout.bias')
        save_fixture()
        with self.assertRaises(RuntimeError):
            frozen.load('small', 'cpu')


if __name__ == '__main__':
    unittest.main()
