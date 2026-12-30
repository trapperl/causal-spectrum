"""Exercise the bridge with disposable private files and a stand-in paired loader."""
import copy
import fcntl
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import parent174 as bridge, guard
else:
    import parent174 as bridge, guard


PIN = 'a'*40


class Tape:
    digest = 'b'*64
    ends = tuple(i*647511//1600 for i in range(1601))

    def __len__(self):
        return 1600

    def read(self, index):
        raise AssertionError('checkpoint verification must never read a recording')


class Parent(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.umask, os.umask(0o077))
        guard.RUNS.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=guard.RUNS)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.enterContext(patch.object(guard, 'RUNS', root))
        self.enterContext(patch.object(guard, '_verified', (PIN, guard.now(), guard.utc())))
        self.enterContext(patch.object(guard, '_driver_bytes', return_value=None))
        self.tape = Tape()
        self.tape.rgb, self.tape.pcm = root/'rgb', root/'pcm'
        self.folder = folder = root/'173-paired'
        folder.mkdir(mode=0o700)
        (folder/'lock').touch()
        self.model = folder/'model-000009.pt'
        self.model.write_bytes(b'original')
        self.current = folder/'current.json'
        self.args = args = SimpleNamespace(parent=folder, out=root/'174-paired', pin=PIN,
                                           continuation=False, device='cuda', existing_bytes=1<<20,
                                           noise=root/'noise.so', index=root/'i', captions=root/'c')
        for path in (args.noise, args.index, args.captions, self.tape.rgb, self.tape.pcm):
            path.write_bytes(b'input')
        curve = [dict(steps_per_model=448+600*i, reference=dict(records=400),
                      enhanced=dict(records=400), **{'pass': i}) for i in (1, 2)]
        self.state = dict(status='complete', generation=9, digest=guard._digest(self.model),
                          identity=dict(pin=bridge.PIN173, gpu=True,
                                        tape=self.tape.digest+':'+guard._digest(args.noise)),
                          cursor=dict(passes=2, group=0, updates=[1648, 1648], train_count=1200,
                                      reason='time_budget', seed=173, curve=curve, versions={}))
        self.current.write_text(json.dumps(self.state))
        self.obj = dict(pin=bridge.PIN173, training_digest=self.tape.digest, train_count=1200,
                        epoch=2, group=0, curve=copy.deepcopy(curve), versions={},
                        arms=[dict(paired=True, stats=dict(enhanced=i, updates=1648))
                              for i in (False, True)])
        self.paired = Mock()
        self.paired.steps.side_effect = lambda epoch, group, n: 448+4*(epoch*(n//8)+group)
        self.paired.verify.side_effect = lambda f, *_: f.read() == b'original'
        self.paired.train.load.side_effect = lambda f: self.obj if f.read() == b'original' else None
        self.enterContext(patch.object(bridge, '_paired', return_value=self.paired))

    def parent(self):
        return bridge.parent(self.args, self.tape)

    def snapshot(self):
        return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.folder.iterdir()}

    def test_verified_pair_locked_across_child_and_resume(self):
        before = self.snapshot()
        with self.parent() as (obj, digest), bridge.job(self.args, self.tape, digest) as g:
            self.assertIs(obj, self.obj)
            self.assertEqual(digest, self.state['digest'])
            self.assertEqual(self.paired.verify.call_args.args[1:],
                             (self.args.noise, bridge.PIN173, 2, 0, 1200))
            self.assertEqual(g.identity, dict(pin=PIN, gpu=True,
                                              tape=digest+':'+self.state['identity']['tape']))
            with (self.folder/'lock').open('rb') as lock, self.assertRaises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            saved = g.save(lambda f: f.write(b'child'), lambda f: f.read() == b'child',
                           dict(group=1), status='paused')
        self.assertEqual(before, self.snapshot())
        self.args.continuation = True
        with self.parent() as (_, digest), bridge.job(self.args, self.tape, digest) as g:
            self.assertEqual(g.load(lambda f: f.read()), b'child')
            g.save(lambda f: f.write(b'next'), lambda f: f.read() == b'next',
                   dict(group=2), status='complete')
        self.assertFalse(saved.exists())
        self.assertEqual(before, self.snapshot())
        self.assertEqual(json.loads((self.args.out/'current.json').read_bytes())['status'], 'complete')

    def test_closed_on_mismatched_cursor_or_tail(self):
        for keys, value in [
                (('status',), 'paused'), (('status',), 'failed'), (('digest',), 'bad'),
                (('identity', 'pin'), PIN), (('identity', 'gpu'), False),
                (('identity', 'tape'), self.tape.digest+':tail:'+guard._digest(self.args.noise)),
                (('cursor', 'group'), 1), (('cursor', 'train_count'), 1600),
                (('cursor', 'passes'), 1), (('cursor', 'updates'), [1648, 1647]),
                (('cursor', 'curve', 0, 'reference', 'records'), 61),
                (('cursor', 'curve', 1, 'steps_per_model'), 1647)]:
            state = copy.deepcopy(self.state)
            node = state
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] = value
            self.current.write_text(json.dumps(state))
            with self.subTest(keys=keys), self.assertRaises(RuntimeError), self.parent():
                self.fail()
        self.paired.verify.assert_not_called()
        self.assertFalse(self.args.out.exists())

    def test_source_integrity_and_model_metadata(self):
        self.args.noise.write_bytes(b'other')
        with self.assertRaises(RuntimeError), self.parent():
            self.fail()
        self.args.noise.write_bytes(b'input')
        self.model.write_bytes(b'other')
        with self.assertRaises(RuntimeError), self.parent():
            self.fail()
        self.paired.verify.assert_not_called()
        self.model.write_bytes(b'original')
        good = self.obj
        for key, value in [('training_digest', 'wrong'), ('epoch', 1), ('arms', good['arms'][:1]),
                           ('arms', good['arms'][::-1]), ('group', 1)]:
            self.obj = {**good, key: value}
            with self.subTest(field=key), self.assertRaises(RuntimeError), self.parent():
                self.fail()
        self.obj = good
        self.paired.verify.side_effect = lambda *_: False
        with self.assertRaises(RuntimeError), self.parent():
            self.fail()

    def test_path_and_budget_protection(self):
        before = self.snapshot()
        for key, value in [('out', self.folder), ('out', self.folder/'new'),
                           ('parent', self.folder.parent), ('device', 'cpu'), ('tail', True)]:
            with patch.object(self.args, key, value, create=True), \
                    self.assertRaises(RuntimeError), self.parent():
                self.fail()
        self.args.existing_bytes = 1
        with self.parent() as (_, digest), self.assertRaises(RuntimeError), \
                bridge.job(self.args, self.tape, digest):
            self.fail()
        self.args.out.symlink_to(self.folder)
        with self.assertRaises(RuntimeError), self.parent():
            self.fail()
        self.assertEqual(self.snapshot(), before)

    def test_recheck_parent_before_child_commit(self):
        with self.assertRaises(RuntimeError), self.parent() as (_, digest), \
                bridge.job(self.args, self.tape, digest) as g:
            saved = g.save(lambda f: f.write(b'safe'), lambda f: f.read() == b'safe', {})
            self.model.write_bytes(b'external modification')
            g.save(lambda f: f.write(b'bad'), lambda f: True, {}, status='complete')
        state = json.loads((self.args.out/'current.json').read_bytes())
        self.assertEqual(state['status'], 'failed')
        self.assertEqual(saved.read_bytes(), b'safe')
        self.assertEqual(state['digest'], guard._digest(saved))


if __name__ == '__main__':
    unittest.main()
