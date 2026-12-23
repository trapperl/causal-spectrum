"""Exercise checkpoint recovery and local run exclusion."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from night_store import checkpoint, lock, restore, write


class NightStoreTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / 'runs' / 'night'
        self.gpu = self.root / 'runs' / '.night-gpu.lock'
        runs = patch('night_store.RUNS', self.gpu.parent)
        runs.start()
        self.addCleanup(runs.stop)

    def test_nonblocking_locks_and_exception_release(self):
        other = self.out.parent / 'different'
        with self.assertRaises(KeyboardInterrupt):
            with lock(self.out, self.gpu):
                self.assertFalse(list(self.out.iterdir()))
                with self.assertRaises(RuntimeError), lock(self.out):
                    self.fail('overlapping output')
                with self.assertRaises(RuntimeError), lock(other, self.gpu):
                    self.fail('overlapping GPU use')
                with lock(other):
                    pass
                raise KeyboardInterrupt
        with lock(self.out, self.gpu):
            pass

    def test_gpu_lock_stays_local(self):
        with self.assertRaises(ValueError), lock(self.out, self.root / 'outside'):
            self.fail('external lock file')
        redirect = self.gpu.parent / 'redirect'
        redirect.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError), lock(self.out, redirect / 'outside'):
            self.fail('redirected lock directory')
        self.gpu.symlink_to(self.root / 'outside')
        with self.assertRaises(OSError), lock(self.out, self.gpu):
            self.fail('redirected lock file')
        self.assertFalse((self.root / 'outside').exists())

    def test_roundtrip_and_atomic_update(self):
        path = self.out / 'seed.json.gz'
        report = self.out / 'report.json'
        for i in range(2):
            obj = dict(seed=i, diagnostics=[True, None, 1.25, 'ú'])
            checkpoint(path, obj)
            write(report, obj)
            self.assertEqual(restore(path), obj)
            self.assertEqual(json.loads(report.read_text()), obj)
        with self.assertRaises(ValueError):
            checkpoint(path, dict(x=float('nan')))
        self.assertEqual(restore(path), obj)

    def test_corruption_does_not_restart_silently(self):
        path = self.out / 'seed.json.gz'
        checkpoint(path, dict(seed=123))
        valid = path.read_bytes()
        wrapper = json.loads(gzip.decompress(valid))
        wrapper['data']['seed'] = 456
        for damaged in [valid[:-1], b'', b'bad', gzip.compress(b'{}'),
                        gzip.compress(json.dumps(wrapper).encode())]:
            path.write_bytes(damaged)
            with self.assertRaises(ValueError):
                restore(path)
        with self.assertRaises(FileNotFoundError):
            restore(self.out / 'missing')

    def test_interruption_preserves_last_complete_state(self):
        for writer, name in [(write, 'summary.json'), (checkpoint, 'seed.json.gz')]:
            path = self.out / name
            writer(path, dict(seed=1))
            original = path.read_bytes()
            for operation in ('fsync', 'replace'):
                with patch('night_store.os.' + operation, side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        writer(path, dict(seed=2))
                self.assertEqual(path.read_bytes(), original)
                self.assertFalse(list(self.out.glob('.night-*')))


if __name__ == '__main__':
    unittest.main()
