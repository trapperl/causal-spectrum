"""Runner checks using a synthetic tape and a strict disposable command stub."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import run
else:
    import run


WORKER = """#!/usr/bin/env python3
import os, resource, sys
from pathlib import Path

family, op, *a = sys.argv[1:]
assert 0 < resource.getrlimit(resource.RLIMIT_AS)[0] <= 10 << 30
assert 0 < resource.getrlimit(resource.RLIMIT_FSIZE)[0] <= 512 << 20
if family == 'grow':
    assert op == 'info'
    print(Path(a[0]).read_text())
    sys.exit(0)
assert family == 'jepa'
def info(n):
    return f'CSJEPA1 records {n} frames {2*n} contexts 5'
def read(path):
    assert not os.stat(path).st_mode & 0o077
    rows = []
    with open(path, 'rb') as f:
        while tag := f.read(1):
            assert tag == b'B'
            text = f.read(int.from_bytes(f.read(4), 'little'))
            n = int.from_bytes(f.read(4), 'little')
            assert n == 2 and len(f.read(5072*n)) == 5072*n and f.read(1) == b'E'
            rows.append(int(text))
    return rows
if op == 'info':
    print(info(int(Path(a[0]).read_text())))
elif op == 'compare':
    assert Path(a[0]).read_text() == '101' and read(a[1]) == [101, 102, 103]
    if len(a) == 3:
        assert 'CSWORLD8 revision 1' in Path(a[2]).read_text()
    print('CSJEPA1 comparison records 3 reference', int(len(a) == 3))
else:
    rows = read(a[-1])
    if op == 'fit':
        assert len(a) == 2 and rows == list(range(5))
        n = 0
    else:
        assert op == 'resume' and len(a) == 3
        start = int(Path(a[0]).read_text())
        n = start + len(rows)
        assert 1 <= len(rows) <= 100 and n <= 101 and rows == list(range(start, n))
    with open(a[-2], 'x') as f:
        f.write(str(n))
    print(info(n))
"""


class Training(unittest.TestCase):
    def setUp(self):
        run.RUNS.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=run.RUNS)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = a = argparse.Namespace(
            world=self.root / 'world', out=self.root / 'save', pin='a'*40,
            reference=self.root / 'ref', index=self.root / 'index', captions=self.root / 'words',
            continuation=False, pause_after=0, existing_bytes=10_000_000)
        a.world.write_text(WORKER)
        a.world.chmod(0o700)
        a.reference.write_text('CSWORLD8 revision 1 sources_started 101 open 0')
        a.index.write_text(json.dumps([dict(id=i, first=2*i, frames=2) for i in range(104)]))
        a.captions.write_text(json.dumps([dict(id=i, av=['old', str(i)]) for i in range(104)]))
        (self.root / 'train.rgb').write_bytes(bytes(3072*208))
        (self.root / 'train.pcm').write_bytes(bytes(2000*208))
        self.tape = run.continuous.Tape(self.root, a.index, a.captions, count=104, frames=208)

    def train(self):
        with redirect_stdout(io.StringIO()):
            return run.run(self.args, self.tape, fit=5, train=101)

    def current(self):
        return json.loads((self.args.out / 'current.json').read_text())

    def test_resume_and_no_replay(self):
        a = self.args
        before = run.digest(a.reference)
        a.pause_after = 1
        paused = self.train()
        self.assertEqual((paused['status'], paused['next']), ('paused', 100))
        self.assertGreater(paused['projected_s'], 0)
        self.assertEqual(paused, self.current())
        with self.assertRaises(FileExistsError):
            self.train()
        a.continuation, a.pause_after = True, 0
        a.pin = 'b'*40
        with self.assertRaises(ValueError):
            self.train()
        a.pin = 'a'*40
        done = self.train()
        self.assertEqual(done['status'], 'complete')
        self.assertEqual(done['comparison'], 'CSJEPA1 comparison records 3 reference 1\n')
        self.assertEqual(done['next'], 101)
        self.assertEqual(done['digest'], run.digest(run.snapshot(a.out, 101)))
        self.assertEqual([row[:3] for row in done['stages']],
                         [['fit', 0, 5], ['resume', 0, 100],
                          ['resume', 100, 101], ['compare', 101, 104]])
        self.assertEqual(before, run.digest(a.reference))
        self.assertEqual({p.name for p in a.out.iterdir()}, {'model-0101.jepa', 'current.json', 'lock'})
        with self.assertRaises(ValueError):
            self.train()

    def test_no_reference(self):
        self.args.reference = None
        self.assertIn('reference 0', self.train()['comparison'])

    def test_limits_and_bad_reference(self):
        self.args.existing_bytes = run.DISK
        with self.assertRaises(ValueError):
            self.train()
        self.args.existing_bytes = 10_000_000
        with patch.object(run, 'STAGE', 4096), self.assertRaises(ValueError):
            self.train()
        self.args.reference.write_text('CSWORLD8 revision 1 sources_started 1600 open 0')
        with self.assertRaises(ValueError):
            self.train()
        self.assertEqual(self.current()['stages'], [])

    def test_incomplete_producer(self):
        with patch.object(run, 'emit', lambda t, a, b, out: out.write(b'BE')):
            with self.assertRaises(ValueError):
                self.train()
        self.assertEqual(self.current()['stages'], [])
        self.assertFalse(list(self.args.out.glob('*.jepa')))

    def test_worker_failure_preserves_last_verified_cursor(self):
        self.args.world.write_text(WORKER.replace("n = start + len(rows)",
                                                  "sys.exit(2) if start else None\n        n = len(rows)"))
        with self.assertRaises(subprocess.CalledProcessError):
            self.train()
        self.assertEqual(self.current()['next'], 100)
        self.assertEqual(self.current()['digest'], run.digest(run.snapshot(self.args.out, 100)))
        self.args.continuation = True
        with self.assertRaises(ValueError):
            self.train()

    def test_reload_mismatch(self):
        self.args.world.write_text(WORKER.replace("print(info(int(Path(a[0]).read_text())))",
                                                  "print(info(0) + ' changed')"))
        with self.assertRaises(ValueError):
            self.train()
        self.assertEqual(self.current()['stages'], [])

    def test_projection_stop_keeps_model(self):
        # A measured fit and chunk can force an early stop even though both
        # individually fit the stage limit.
        stamps = [0, 0, 0, 0, run.NS, run.NS, run.NS, 301*run.NS]
        with patch.object(run, 'WALL', 1800), patch.object(run, 'boundary', return_value=20), \
             patch.object(run, 'now', side_effect=stamps):
            state = self.train()
        self.assertEqual(state['status'], 'time_stop')
        self.assertGreater(state['projected_s'], 1800)
        self.assertEqual(state['next'], 20)
        self.assertEqual(state['digest'], run.digest(run.snapshot(self.args.out, state['next'])))


if __name__ == '__main__':
    unittest.main()
