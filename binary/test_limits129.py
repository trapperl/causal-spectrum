"""129. Exercise the run contract locally with a memory meter and JSON weights."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import limits129 as limits


CODE = 'f'*40


class Budget(unittest.TestCase):
    def setUp(self):
        root = Path('runs')
        if root.is_symlink():
            raise ValueError('Invalid project run directory')
        root.mkdir(exist_ok=True)
        directory = self.enterContext(TemporaryDirectory(dir=root))
        self.out = Path(directory)/'129-rank'
        self.enterContext(patch.object(limits, 'OUT', self.out))
        self.enterContext(patch.dict(limits.os.environ, RANK129_START='1000'))
        self.clock = self.enterContext(patch.object(limits.time, 'time', return_value=1010))
        fake = Mock()
        fake.__version__ = 'test'
        fake.version.cuda = 'test'
        self.gpu = fake.cuda
        self.gpu.get_device_name.return_value = 'NVIDIA GeForce RTX 4090'
        self.gpu.mem_get_info.return_value = (21*2**30, 24*2**30)
        self.gpu.max_memory_reserved.return_value = 2**30
        self.gpu.max_memory_allocated.return_value = 2**29
        fake.save.side_effect = lambda obj, f: f.write(json.dumps(obj).encode())
        fake.load.side_effect = lambda p, **kw: json.loads(p.read_bytes())
        self.load = fake.load
        self.enterContext(patch.dict(sys.modules, torch=fake))

    def job(self, resume=False):
        return limits.Run(self.out, CODE, resume)

    def read(self, name):
        return json.loads((self.out/name).read_bytes())

    def test_interrupt_resume_and_finish(self):
        self.assertEqual(limits.LIMIT, 34200)
        self.assertEqual(limits.clock(self.out, CODE, False), (1000, 34165))
        with self.assertRaises(KeyboardInterrupt), self.job() as run:
            self.gpu.set_per_process_memory_fraction.assert_called_once_with(17/24, device=0)
            run.stage = 'ranker'
            run.save(dict(step=12))
            run.partial(dict(step=12))
            raise KeyboardInterrupt
        self.assertEqual(self.read('partial.json')['step'], 12)
        self.assertEqual(self.read('partial.json')['stop_reason'], 'KeyboardInterrupt')
        self.clock.return_value = 2000
        limits.os.environ['RANK129_START'] = '2000'
        self.assertEqual(limits.clock(self.out, CODE, True), (1000, 33175))
        with self.job(True) as run:
            self.assertLessEqual(run.remaining(), 33020)
            self.assertEqual(run.load(), {'step': 12})
            self.load.assert_called_once_with(self.out/'checkpoint.pt', map_location='cpu',
                                              weights_only=True)
            for name in ('decoder.pt', 'ranker.pt'):
                run.export(name, [1, 2])
            run.finish(dict(passed=False))
        self.assertFalse(self.read('summary.json')['passed'])
        with self.assertRaises(ValueError):
            limits.clock(self.out, CODE, True)

    def test_reject_bad_paths_and_duplicates(self):
        with self.assertRaises(ValueError):
            limits.clock(self.out.parent, CODE, False)
        with self.assertRaises(ValueError):
            limits.clock(self.out, 'invalid', False)
        with self.assertRaises(ValueError):
            limits.clock(self.out, CODE, True)
        with self.job() as run:
            with self.assertRaises(ValueError):
                run.export('../outside.pt', {})
            with self.assertRaises(ValueError):
                run.load()
        with self.assertRaises(FileExistsError):
            limits.clock(self.out, CODE, False)
        with self.assertRaises(ValueError):
            limits.clock(self.out, CODE, True)

    def test_reject_changed_state_or_expired_window(self):
        with self.job() as run:
            run.save({})
        with self.assertRaises(ValueError):
            limits.clock(self.out, 'a'*40, True)
        link = self.out/'alias'
        link.symlink_to('checkpoint.pt')
        with self.assertRaises(ValueError):
            limits.clock(self.out, CODE, True)
        link.unlink()
        self.clock.return_value = 1000+limits.LIMIT
        with self.assertRaises(TimeoutError):
            limits.clock(self.out, CODE, True)

    def test_checkpoint_due_and_failures(self):
        with self.job() as run:
            self.assertFalse(run.due())
            run.last_save -= 901
            self.assertTrue(run.due())
            run.save(dict(step=1))
            self.assertFalse(run.due())
            with self.assertRaises(TypeError):
                run.save(dict(step=object()))
            self.assertEqual(self.read('checkpoint.pt')['state']['step'], 1)
            with self.assertRaises(ValueError):
                run.partial(dict(value=float('inf')))
            with self.assertRaises(ValueError):
                run.partial(dict(value='x'*limits.MAX_JSON))
            run.last_save -= 1501
            with self.assertRaises(TimeoutError):
                run.check()

    def test_device_memory_and_version(self):
        with patch.object(limits.np, '__version__', 'other'), self.assertRaises(RuntimeError):
            limits.device()
        with self.job() as run:
            self.gpu.max_memory_reserved.return_value = limits.GPU+1
            with self.assertRaises(MemoryError):
                run.check()
        self.gpu.mem_get_info.return_value = (18*2**30, 24*2**30)
        with self.assertRaises(MemoryError):
            limits.device()
        self.gpu.get_device_name.return_value = 'another GPU'
        with self.assertRaises(RuntimeError):
            limits.device()
