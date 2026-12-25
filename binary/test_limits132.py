"""132. Test the local watchdog and file contract with simulated PyTorch I/O."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import limits132 as guard


CODE = 'f'*40


class RunTests(unittest.TestCase):
    def setUp(self):
        root = Path('runs')
        if root.is_symlink():
            raise ValueError('Expected a local runs directory')
        root.mkdir(exist_ok=True)
        self.out = Path(self.enterContext(TemporaryDirectory(dir=root)))/'132-cross'
        self.enterContext(patch.object(guard, 'OUT', self.out))
        self.enterContext(patch.dict(guard.os.environ, CROSS132_START='1000'))
        self.clock = self.enterContext(patch.object(guard.time, 'time', return_value=1010))
        self.torch = Mock()
        self.torch.__version__ = 'test'
        self.torch.version.cuda = 'test'
        self.gpu = self.torch.cuda
        self.gpu.get_device_name.return_value = 'NVIDIA GeForce RTX 4090'
        self.gpu.mem_get_info.return_value = (21*2**30, 24*2**30)
        self.gpu.max_memory_reserved.return_value = 2**30
        self.gpu.max_memory_allocated.return_value = 2**29
        self.torch.save.side_effect = lambda obj, f: f.write(json.dumps(obj).encode())
        self.torch.load.side_effect = lambda p, **kw: json.loads(p.read_bytes())
        self.enterContext(patch.dict(sys.modules, torch=self.torch))

    def run_job(self, resume=False):
        return guard.Run(self.out, CODE, resume)

    def read(self, name):
        return json.loads((self.out/name).read_bytes())

    def test_interruption_preserves_time_progress_and_peaks(self):
        self.assertEqual(guard.LIMIT, 34200)
        self.assertEqual(guard.clock(self.out, CODE, False), (1000, 34165))
        with self.assertRaises(KeyboardInterrupt), self.run_job() as job:
            self.gpu.set_per_process_memory_fraction.assert_called_once_with(17/24, device=0)
            job.stage = 'train-m2'
            job.save(dict(name='m2', step=128))
            job.partial(dict(step=128))
            raise KeyboardInterrupt
        partial = self.read('partial.json')
        self.assertEqual(partial['step'], 128)
        self.assertEqual(partial['status'], 'stopped')
        self.assertEqual(partial['stop_reason'], 'KeyboardInterrupt')
        self.clock.return_value = 2000
        guard.os.environ['CROSS132_START'] = '2000'
        self.assertEqual(guard.clock(self.out, CODE, True), (1000, 33175))
        self.gpu.max_memory_reserved.return_value = 2**29
        with self.run_job(True) as job:
            self.assertLessEqual(job.remaining(), 33020)
            self.assertEqual(job.load(), dict(name='m2', step=128))
            self.torch.load.assert_called_once_with(self.out/'checkpoint.pt', map_location='cpu',
                                                    weights_only=True)
            job.finish(dict(passed=False))
        result = self.read('summary.json')
        self.assertEqual(result['status'], 'complete')
        self.assertFalse(result['passed'])
        self.assertEqual(result['resources']['cuda_reserved_peak_bytes'], 2**30)
        with self.assertRaises(ValueError):
            guard.clock(self.out, CODE, True)

    def test_exports_are_write_once(self):
        with self.run_job() as job:
            for name in ('../other.pt', 'm0.pt', 'm6.pt', 'checkpoint.pt', 'decoder.pt'):
                with self.assertRaises(ValueError):
                    job.export(name, {})
            for i in range(1, 6):
                job.export(f'm{i}.pt', [i])
            job.save({})
        with self.run_job(True) as job:
            for i in range(1, 6):
                with self.assertRaises(FileExistsError):
                    job.export(f'm{i}.pt', [])
                self.assertEqual(self.read(f'm{i}.pt'), [i])

    def test_paths_duplicates_and_changed_environment(self):
        for args in [(self.out.parent, CODE, False), (self.out, 'abc', False), (self.out, CODE, True)]:
            with self.assertRaises(ValueError):
                guard.clock(*args)
        with self.run_job() as job:
            with self.assertRaises(ValueError):
                job.load()
            job.save({})
        with self.assertRaises(FileExistsError):
            guard.clock(self.out, CODE, False)
        with self.assertRaises(ValueError):
            guard.clock(self.out, 'b'*40, True)
        link = self.out/'alias'
        link.symlink_to('checkpoint.pt')
        with self.assertRaises(ValueError):
            guard.clock(self.out, CODE, True)
        link.unlink()
        self.torch.__version__ = 'changed'
        with self.assertRaises(ValueError), self.run_job(True):
            self.fail('Accepted a different environment')
        self.clock.return_value = 1000+guard.LIMIT-180
        with self.assertRaises(TimeoutError):
            guard.clock(self.out, CODE, True)

    def test_checkpoint_atomicity_and_deadline(self):
        with self.run_job() as job:
            self.assertFalse(job.due())
            job.last_save -= 901
            self.assertTrue(job.due())
            job.save(dict(step=12))
            self.assertFalse(job.due())
            with self.assertRaises(TypeError):
                job.save(dict(bad=object()))
            self.assertEqual(self.read('checkpoint.pt')['state'], dict(step=12))
            with self.assertRaises(ValueError):
                job.partial(dict(a=float('nan')))
            with self.assertRaises(ValueError):
                job.partial(dict(a='x'*guard.MAX_JSON))
            job.last_save -= 1501
            with self.assertRaises(TimeoutError):
                job.check()

    def test_device_and_resource_caps(self):
        with self.run_job() as job:
            with patch.object(guard.base.shutil, 'disk_usage') as usage:
                usage.return_value.free = guard.MAX_FILE
                with self.assertRaises(OSError):
                    job.save({})
            with patch.object(guard.base.resource, 'getrusage') as stats:
                stats.return_value.ru_maxrss = guard.HOST//1024
                with self.assertRaises(MemoryError):
                    job.check()
            self.gpu.max_memory_reserved.return_value = guard.GPU+1
            with self.assertRaises(MemoryError):
                job.check()
        self.gpu.mem_get_info.return_value = (18*2**30, 24*2**30)
        with self.assertRaises(MemoryError):
            guard.device()
        self.gpu.get_device_name.return_value = 'different'
        with self.assertRaises(RuntimeError):
            guard.device()

    def test_checkpoint_must_match_original_run(self):
        with self.run_job() as job:
            job.save({})
        data = self.read('checkpoint.pt')
        data['start'] += 1
        (self.out/'checkpoint.pt').write_text(json.dumps(data))
        with self.run_job(True) as job, self.assertRaises(ValueError):
            job.load()
