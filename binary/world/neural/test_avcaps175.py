"""Synthetic prefix only. No real source, media decode, PyTorch or network."""
import json
import os
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

if __package__:
    from . import avcaps175 as av
else:
    import avcaps175 as av


class Manifest(unittest.TestCase):
    def setUp(self):
        av.guard.RUNS.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=av.guard.RUNS)
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)
        root = self.root = self.project/'data'
        root.mkdir()
        self.index, self.words = root/'index', root/'captions'
        self.map, self.out = root/'approved', root/'manifest'
        self.parent = root/'parent'
        self.parent.mkdir()
        self.args = [root, self.index, self.words, self.map, self.out, self.parent]
        self.files = [dict(id=i, file=f'{i}.mp4') for i in range(av.COUNT)]
        self.names = [dict(id=i, av=['reserved', f'text {i}']) for i in range(av.COUNT)]
        self.names[0]['av'] = ['reserved', 'reserved', '\0雪']
        self.names[128]['av'] = ['private', '\0雪', 'selected']
        self.names[1200]['av'] = ['withheld', 'selected']
        self.lengths = [404]*489 + [405]*1111
        self.lengths[0], self.lengths[-1] = 55, 754
        self.store()
        for name in ('train.rgb', 'train.pcm'):
            (root/name).write_bytes(b'synthetic')
        # Keep all 1,600 ordinals and actual caption logic. Shrink only
        # the size of each old dense file at its initial metadata check.
        identity = av.data.continuous.identity
        self.enterContext(patch.object(av.data.continuous, 'identity',
                                       side_effect=lambda f, n: identity(f, 1)))
        self.enterContext(patch.object(av.data175, '_decode', side_effect=AssertionError))
        self.enterContext(patch.object(av.data.Tape, 'read', side_effect=AssertionError))
        self.bind()

    def store(self):
        rows = []
        offset = 0
        for i, n in enumerate(self.lengths):
            rows.append(dict(id=i, first=offset, frames=n))
            offset += n
        self.assertEqual(offset, 647511)
        # Parsing either tail would fail. Only the approved prefix is read.
        for path, content in ((self.words, self.names), (self.index, rows)):
            path.write_bytes(json.dumps(content).encode()[:-1]+b',\xffclosed')
        self.store_map()

    def store_map(self):
        self.map.write_bytes(b''.join(json.dumps(r).encode()+b'\n' for r in self.files))

    def bind(self):
        self.digest = av.data.Tape(*self.args[:3]).digest
        state = dict(status='complete', cursor=dict(train_count=1200, group=0),
                     identity=dict(pin=av.PIN173, gpu=True, tape=self.digest+':'+'a'*64))
        (self.parent/'current.json').write_text(json.dumps(state))

    def test_prepare_verify(self):
        for r in self.files:
            (self.root/r['file']).write_bytes(b'x')
        tape = av.prepare(*self.args)
        self.assertEqual(tape.train_count, 1200)
        self.assertEqual(tape.media_bytes, 1600)
        self.assertEqual(tape.captions[0], '\0雪'.encode())
        self.assertEqual(tape.captions[128], b'selected')
        self.assertEqual(tape.captions[1200], b'')
        self.assertEqual(tape._rows[0][-1], 55)
        self.assertEqual(tape._rows[-1][-1], 480)
        saved = self.out.read_bytes()
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o600)
        self.assertEqual(av.verify(*self.args).digest, tape.digest)
        with self.assertRaises(RuntimeError):
            av.prepare(*self.args)
        self.assertEqual(saved, self.out.read_bytes())
        self.out.write_bytes(saved.replace(b'selected', b'fakeword'))
        with self.assertRaises(RuntimeError):
            av.verify(*self.args)
        self.out.write_bytes(saved)
        stamp = (self.root/'train.rgb').stat()
        os.utime(self.root/'train.rgb', ns=(stamp.st_atime_ns, stamp.st_mtime_ns+1000000000))
        with self.assertRaises(RuntimeError):
            av.verify(*self.args)

    def test_archive_manifest_does_not_read_payloads(self):
        archive = self.root/'source.zip'
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for item in self.files:
                z.writestr(item['file'], b'clip')
            z.writestr('closed.mp4', b'closed')
        previous = set(self.root.iterdir())
        with patch.object(zipfile.ZipFile, 'open', side_effect=AssertionError):
            t = av.prepare(*self.args, archive=archive)
            self.assertEqual(av.verify(*self.args, archive=archive).digest, t.digest)
            self.assertEqual(t.media_bytes, archive.stat().st_size)
            self.assertEqual(t.train_count, 1200)
            self.assertEqual(len(t), 1600)
            self.assertEqual(set(self.root.iterdir()) - previous, {self.out})

    def test_sibling_media_without_links_or_writes(self):
        checkout = self.project/'worktrees'/'large'
        local = checkout/'runs'
        local.mkdir(parents=True)
        archive = self.root/'train.zip'
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for item in self.files:
                z.writestr(item['file'], b'clip')
        originals = (archive, self.root/'train.rgb', self.root/'train.pcm',
                     self.index, self.words, self.map, self.parent/'current.json')

        def stamps():
            return [(p.stat().st_ino, p.stat().st_nlink, p.stat().st_ctime_ns) for p in originals]

        before = stamps()
        args = [*self.args[:4], local/'manifest', self.parent]
        with patch.object(av.guard, 'ROOT', checkout), patch.object(av.guard, 'RUNS', local):
            with self.assertRaises(ValueError):
                av.prepare(*args, archive=archive)
            for root in (self.root/'parent', Path('/'), Path('relative')):
                with self.assertRaises(ValueError):
                    av.prepare(*args, archive=archive, project_root=root)
            with self.assertRaises(ValueError):
                av.prepare(*self.args, archive=archive, project_root=self.project)
            tape = av.prepare(*args, archive=archive, project_root=self.project)
            after = av.verify(*args, archive=archive, project_root=self.project)
            self.assertEqual(tape.digest, after.digest)
            self.assertEqual(tape.media_bytes, archive.stat().st_size)
            self.assertEqual(stamps(), before)

    def test_identity_and_short_source(self):
        first = self.files[0]
        for bad in (dict(first, id=1), dict(first, id='0'), dict(first, label=1)):
            self.files[0] = bad
            self.store_map()
            with self.assertRaises(RuntimeError):
                av.prepare(*self.args)
            self.assertFalse(self.out.exists())
        self.files[0] = first
        self.store_map()
        with self.map.open('ab') as f:
            f.write(b'\xffclosed')
        with self.assertRaises(RuntimeError):
            av.prepare(*self.args)
        self.lengths[0] -= 1
        self.lengths[-1] += 1
        self.store()
        self.bind()
        with self.assertRaises(av.ShortSource):
            av.prepare(*self.args)
        self.assertFalse(self.out.exists())

    def test_paths(self):
        file = self.root/self.files[0]['file']
        file.write_bytes(b'x')
        os.link(file, self.root/self.files[1]['file'])
        with self.assertRaises(ValueError):
            av.prepare(*self.args)
        self.files[0]['file'] = '../outside'
        self.store_map()
        with self.assertRaises(ValueError):
            av.prepare(*self.args)
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
