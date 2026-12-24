"""CPU-only contract tests for 126's budget and restart logic."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import limits126 as limits


CODE = 'a'*40


class TestLimits(unittest.TestCase):
    def setUp(self):
        parent = Path('runs') if Path('runs').is_dir() else Path('.')
        root = self.enterContext(TemporaryDirectory(dir=parent))
        self.out = Path(root)/'126-inquiry'
        self.enterContext(patch.object(limits, 'OUT', self.out))
        self.enterContext(patch.dict(limits.os.environ, INQUIRY126_START='10000'))
        self.now = self.enterContext(patch.object(limits.time, 'time', return_value=10018))
        self.gpu = Mock()
        self.gpu.get_device_name.return_value = 'NVIDIA GeForce RTX 4090'
        self.gpu.max_memory_reserved.return_value = 2**30
        self.gpu.max_memory_allocated.return_value = 2**29
        self.gpu.mem_get_info.return_value = (21*2**30, 24*2**30)
        self.torch = SimpleNamespace(
            __version__='test', version=SimpleNamespace(cuda='test'), cuda=self.gpu,
            save=lambda obj, f: f.write(json.dumps(obj).encode()),
            load=Mock(side_effect=lambda p, **kw: json.loads(p.read_bytes())))
        self.enterContext(patch.dict(sys.modules, torch=self.torch))

    def job(self, resume=False):
        return limits.Run(self.out, CODE, resume)

    def read(self, name):
        return json.loads((self.out/name).read_bytes())

    def test_resume_preserves_time_and_state(self):
        with self.assertRaises(KeyboardInterrupt):
            with self.job() as run:
                self.gpu.set_per_process_memory_fraction.assert_called_once_with(17/24, device=0)
                run.stage = 'train'
                run.save(dict(step=30))
                run.partial(dict(step=30, loss=0.75))
                raise KeyboardInterrupt
        self.assertEqual(self.read('partial.json')['stop_reason'], 'KeyboardInterrupt')
        self.assertEqual(self.read('partial.json')['step'], 30)
        self.now.return_value = 11000
        self.assertEqual(limits.clock(self.out, CODE, True), (10000, limits.LIMIT-1025))
        with self.job(True) as run:
            self.assertLessEqual(run.remaining(), limits.LIMIT-1180)
            self.assertEqual(run.load(), {'step': 30})
            self.torch.load.assert_called_once_with(self.out/'checkpoint.pt', map_location='cpu',
                                                    weights_only=True)
            for name in ('small.pt', 'transformer.pt', 'large.pt'):
                self.assertEqual(run.export(name, [5]), 3)
            run.finish(dict(passed=False))
        self.assertEqual(self.read('summary.json')['status'], 'complete')
        with self.assertRaises(ValueError):
            with self.job(True):
                self.fail('Resumed a completed run')

    def test_incomplete_save_preserves_checkpoint(self):
        with self.job() as run:
            run.save({'step': 1})
            with self.assertRaises(ValueError):
                run.export('../escape.pt', {})
            with self.assertRaises(TypeError):
                run.save({'step': object()})
            self.assertEqual(self.read('checkpoint.pt')['state'], {'step': 1})
            with self.assertRaises(ValueError):
                run.partial(dict(loss=float('nan')))
            with self.assertRaises(ValueError):
                run.partial(dict(trace='x'*limits.MAX_JSON))

    def test_reject_bad_output_or_identity(self):
        with self.assertRaises(ValueError):
            limits.clock(self.out.parent, CODE, False)
        with self.assertRaises(ValueError):
            limits.clock(self.out, 'bad', False)
        with self.job() as run:
            run.save({})
        with self.assertRaises(FileExistsError):
            limits.clock(self.out, CODE, False)
        with self.assertRaises(ValueError):
            limits.clock(self.out, 'b'*40, True)
        self.now.return_value = 10000 + limits.LIMIT
        with self.assertRaises(TimeoutError):
            limits.clock(self.out, CODE, True)

    def test_deadlines_and_memory(self):
        with self.job() as run:
            self.assertFalse(run.due())
            run.last_save -= 901
            self.assertTrue(run.due())
            run.save({})
            self.assertFalse(run.due())
            run.last_save -= 1501
            with self.assertRaises(TimeoutError):
                run.check()
            run.last_save += 1501
            self.gpu.max_memory_reserved.return_value = limits.GPU + 1
            with self.assertRaises(MemoryError):
                run.check()
            with patch.object(limits.shutil, 'disk_usage', return_value=SimpleNamespace(free=1)):
                with self.assertRaises(OSError):
                    limits._disk(self.out)

    def test_refuse_other_card_or_pressure(self):
        self.gpu.mem_get_info.return_value = (16*2**30, 24*2**30)
        with self.assertRaises(MemoryError):
            limits.device()
        self.gpu.get_device_name.return_value = 'another card'
        with self.assertRaises(RuntimeError):
            limits.device()


if __name__ == '__main__':
    unittest.main()
