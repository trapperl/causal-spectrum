"""No real model, GPU, subprocess or project data is used here."""
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import guard
else:
    import guard


PIN = '7' * 40


def writer(f):
    f.write(memoryview(b'model'))
    f.flush()
    f.write(b'-1')


def reader(f):
    return f.read() if f.seek(0) == 0 else False


class Safety(unittest.TestCase):
    def setUp(self):
        guard.RUNS.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=guard.RUNS)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / 'untouched'
        self.base.write_bytes(b'original')
        self.out = self.root / 'private'
        self.preflight()

    def preflight(self):
        with patch.object(guard, 'ROOT', Path.cwd()), \
             patch.object(guard.subprocess, 'check_output', return_value=PIN + '\n'):
            guard.preflight(PIN)

    def session(self, *, resume=False, existing=8, identity='data'):
        return guard.Guard(self.out, PIN, existing, identity, continuation=resume,
                           inputs=[self.base])

    def manifest(self):
        return json.loads((self.out / 'current.json').read_bytes())

    def test_pause_and_complete(self):
        with self.session() as g:
            self.assertEqual(g.cursor, {})
            path = g.save(writer, reader, dict(epoch=1))
            self.assertEqual(g.load(reader), b'model-1')
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            paused = g.save(writer, reader, dict(epoch=2), status='paused')
            self.assertTrue(paused.is_file())
            self.assertFalse(path.exists())
            self.assertLess(g.since_save, guard.CHUNK)
        state = self.manifest()
        self.assertEqual(state['status'], 'paused')
        self.assertGreater(state['elapsed_ns'], 0)
        self.assertLessEqual(state['started_utc'], state['updated_utc'])
        with self.assertRaises(FileExistsError), self.session():
            self.fail()
        with self.assertRaises(RuntimeError), self.session(resume=True, identity='changed'):
            self.fail()
        self.preflight()
        with self.session(resume=True) as g:
            self.assertEqual(g.cursor, dict(epoch=2))
            self.assertEqual(g.load(reader), b'model-1')
            self.assertEqual(g.path, paused)
            final = g.save(writer, reader, dict(epoch=3), status='complete')
        self.assertEqual(final.read_bytes(), b'model-1')
        self.assertFalse(paused.exists())
        self.assertEqual(self.base.read_bytes(), b'original')
        self.assertGreater(self.manifest()['elapsed_ns'], state['elapsed_ns'])
        self.assertEqual(self.manifest()['status'], 'complete')
        with self.assertRaises(RuntimeError), self.session(resume=True):
            self.fail()

    def test_verification_failure_preserves_parent(self):
        with self.assertRaises(RuntimeError), self.session() as g:
            path = g.save(writer, reader, dict(step=22))
            g.cursor['step'] = 23
            g.save(writer, lambda f: False, dict(step=23))
        self.assertEqual(path.read_bytes(), b'model-1')
        self.assertEqual(self.manifest()['cursor'], dict(step=22))
        self.assertEqual(self.manifest()['status'], 'failed')
        with self.assertRaises(RuntimeError), self.session(resume=True):
            self.fail()

    def test_digest_and_no_overwrite(self):
        with self.session() as g:
            first = g.save(writer, reader, {}, status='paused')
        first.write_bytes(b'corrupt')
        with self.assertRaises(RuntimeError), self.session(resume=True):
            self.fail()
        self.assertEqual(first.read_bytes(), b'corrupt')
        self.out = self.root / 'private-other'
        with self.assertRaises(FileExistsError), self.session() as g:
            occupied = g._slot(1)
            occupied.write_bytes(b'other')
            g.save(writer, reader, {})
        self.assertEqual(occupied.read_bytes(), b'other')

    def test_budget_and_guarded_output(self):
        for amount in [0, guard.DISK - 2*guard.SLOT - guard.RESERVE]:
            with self.assertRaises(RuntimeError), self.session(existing=amount):
                self.fail()
        with patch.object(guard, 'SLOT', 5), self.assertRaises(RuntimeError), self.session() as g:
            g.save(writer, reader, {})
        self.assertLessEqual(g._slot(1).stat().st_size, 5)
        self.out = self.root / 'link'
        self.out.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(RuntimeError), self.session():
            self.fail()
        self.assertFalse((self.root/'lock').exists())

    def test_time_memory_and_sanitization(self):
        with patch.object(guard.Guard, '_watch', return_value=None), \
             self.assertRaises(RuntimeError), self.session() as g:
            self.assertTrue(0 < g.remaining <= guard.WALL)
            self.assertGreater(g.peaks['host_bytes'], 0)
            with self.assertRaises(RuntimeError):
                g.check(gpu_bytes=4*guard.GIB + 1)
            with self.assertRaises(RuntimeError):
                g._measure(driver=11*guard.GIB)
            g.peaks['driver_bytes'] = 0
            g.mark -= guard.CHUNK * guard.NS
            g.check()
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)
        private = 'sample-secret-path'
        with redirect_stderr(io.StringIO()) as s:
            self.assertEqual(guard.safe(lambda: (_ for _ in ()).throw(OSError(private))), 1)
        self.assertNotIn(private, s.getvalue())

    def test_large_slot_and_preserved_paths(self):
        def large(existing=8, resume=False):
            return guard.Guard(self.out, PIN, existing, 'data', slot=guard.LARGE_SLOT,
                               inputs=[self.base], continuation=resume)
        limit = guard.DISK175 - 2*guard.LARGE_SLOT - guard.RESERVE
        self.assertEqual(limit, 18_644_556_800)
        with self.assertRaises(RuntimeError), large(limit):
            self.fail()
        for prefix in ('173-paired', '174-paired'):
            with patch.object(guard, 'RUNS', self.root), \
                    patch.object(self, 'out', self.root/prefix), \
                    self.assertRaises(RuntimeError), large():
                self.fail()
        with self.assertRaises(RuntimeError):
            guard.Guard(self.out, PIN, 8, 'data', slot=guard.LARGE_SLOT+1)
        with large(limit-1) as g:
            self.assertEqual(g.identity['slot_bytes'], guard.LARGE_SLOT)
            g.save(writer, reader, {}, status='paused')
        with self.assertRaises(RuntimeError), self.session(resume=True):
            self.fail()
        with large(resume=True) as g:
            self.assertEqual(g.load(reader), b'model-1')
            g.save(writer, reader, {}, status='complete')
        self.assertEqual(self.base.read_bytes(), b'original')

    def test_retained_pair_disk_scope(self):
        out = self.root/'176-paired'
        limit = guard.DISK176 - 2*guard.LARGE_SLOT - guard.RESERVE

        def large(existing=8, resume=False, disk=guard.DISK176, folder=out):
            return guard.Guard(folder, PIN, existing, 'data', slot=guard.LARGE_SLOT,
                               inputs=[self.base], continuation=resume, disk=disk)

        with self.assertRaises(RuntimeError):
            large(folder=self.root/'175-paired')
        with self.assertRaises(RuntimeError):
            large(disk=guard.DISK176+1)
        with self.assertRaises(RuntimeError):
            guard.Guard(out, PIN, 8, 'data', disk=guard.DISK176)
        with self.assertRaises(RuntimeError), large(limit-1, disk=guard.DISK175):
            self.fail()
        with self.assertRaises(RuntimeError), large(limit):
            self.fail()
        with large(limit-1) as g:
            self.assertEqual(g.identity['disk_bytes'], 23_000_000_000)
            g.save(writer, reader, {}, status='paused')
        with self.assertRaises(RuntimeError), large(resume=True, disk=guard.DISK175):
            self.fail()
        with large(limit-1, resume=True) as g:
            self.assertEqual(g.load(reader), b'model-1')
            g.save(writer, reader, {}, status='complete')
        self.assertEqual(self.base.read_bytes(), b'original')

    def test_scoped_limits(self):
        large = guard.Guard(self.out, PIN, 1, 'data', gpu=True, slot=guard.LARGE_SLOT)
        prior = guard.Guard(self.out, PIN, 1, 'data', gpu=True)
        self.assertEqual(prior.disk, 20_000_000_000)
        self.assertEqual(large.disk, 22_000_000_000)
        with self.assertRaises(RuntimeError):
            prior.check(5*guard.GIB)
        self.assertEqual(guard.HOST175, 12*guard.GIB)
        large.check(18*guard.GIB)
        self.assertGreaterEqual(large.peaks['combined_bytes'], 20*guard.GIB)
        with self.assertRaises(RuntimeError):
            large.check(18*guard.GIB+1)
        with self.assertRaises(RuntimeError):
            large._measure(driver=20*guard.GIB+1)

    def test_large_writer_and_digest_share_the_same_limit(self):
        with patch.object(guard, 'SLOT', 5), patch.object(guard, 'LARGE_SLOT', 8):
            with self.assertRaises(RuntimeError):
                guard._digest(self.base)
            self.assertEqual(len(guard._digest(self.base, slot=8)), 64)
            output = io.BytesIO()
            bounded = guard._Writer(output, 8)
            bounded.write(b'original')
            with self.assertRaises(RuntimeError):
                bounded.write(b'x')
            self.assertEqual(output.getvalue(), b'original')

    def test_sanitized_diagnostic(self):
        def fail():
            guard.stage('verify')
            raise ValueError('private path or data')
        self.addCleanup(guard.stage, 'startup')
        with redirect_stderr(io.StringIO()) as output:
            self.assertEqual(guard.safe(fail, diagnostic=True), 1)
        self.assertRegex(output.getvalue().splitlines()[0],
                         r'^stage=verify exception=ValueError line=[1-9][0-9]*$')
        self.assertNotIn('private', output.getvalue())
        self.assertNotIn(__file__, output.getvalue())
        with self.assertRaises(RuntimeError):
            guard.stage('private')

    def test_pin_and_driver_accounting(self):
        with patch.object(guard, 'ROOT', Path.cwd()), \
             patch.object(guard.subprocess, 'check_output', return_value='a'*40):
            with self.assertRaises(RuntimeError):
                guard.preflight(PIN)
        with self.assertRaises(RuntimeError):
            self.session()
        rows = f'{os.getpid()}, 100\n{os.getpid()}, 200\n0, 500\n'
        with patch.object(guard.subprocess, 'run') as nvidia:
            nvidia.return_value.stdout = rows
            self.assertEqual(guard._driver_bytes(), 300*guard.MIB)
            nvidia.return_value.stdout = f'{os.getpid()}, [N/A]'
            self.assertIsNone(guard._driver_bytes())


if __name__ == '__main__':
    unittest.main()
