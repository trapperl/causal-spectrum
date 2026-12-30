"""Synthetic inputs only. No media or previously saved state required."""
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import continuous
else:
    import continuous


def packet(kind, stride, raw):
    return struct.pack('<cII', kind, stride, len(raw)) + raw


def emit(tape, start=0, stop=3):
    out = io.BytesIO()
    tape.emit(start, stop, out)
    return out.getvalue()


class Continuous(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir='.')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / 'frames.json'
        self.captions = self.root / 'captions.json'
        self.items = [
            dict(id='one', first=0, frames=2),
            dict(id='two', first=2, frames=1),
            dict(id='three', first=3, frames=1),
            dict(id='tail', first=4, frames=1),
        ]
        self.words = [
            dict(id='one', av=['old', '', 'later', '雪']),
            dict(id='two', av=['later', '雪', 'new']),
            dict(id='three', av=['again', 'old', 'new', ' ']),
            dict(id='tail', av=['new', 'forbidden']),
        ]
        self.meta()
        self.images = [bytes([i + 1]) * 3072 for i in range(5)]
        self.samples = [bytes([i + 11]) * 2000 for i in range(5)]
        (self.root / 'train.rgb').write_bytes(b''.join(self.images))
        (self.root / 'train.pcm').write_bytes(b''.join(self.samples))

    def meta(self):
        self.index.write_text(json.dumps(self.items), encoding='utf-8')
        self.captions.write_text(json.dumps(dict(clips=self.words)), encoding='utf-8')

    def tape(self, count=3, frames=4):
        return continuous.Tape(self.root, self.index, self.captions, count=count, frames=frames)

    def test_roundtrip_rotation_and_exclusions(self):
        tape = self.tape()
        self.assertEqual(tape.ends, [0, 2, 3, 4])
        frames = [packet(b'I', 96, rgb) + packet(b'S', 2, pcm)
                  for rgb, pcm in zip(self.images, self.samples)]
        expected = [
            b'B' + packet(b'T', 1, '雪'.encode()) + frames[0] + frames[1] + b'E',
            b'B' + frames[2] + packet(b'T', 1, b'new') + b'E',
            b'B' + frames[3] + b'E',
        ]
        self.assertEqual(emit(tape), b''.join(expected))
        # A newly constructed tape must make the same choices when resuming.
        for i, row in enumerate(expected):
            self.assertEqual(emit(self.tape(), i, i+1), row)
        self.assertEqual(emit(tape, 0, 2) + emit(tape, 2, 3), emit(tape))

    def test_no_tail_reads(self):
        original = os.pread
        reads = []

        def bounded(fd, size, offset):
            self.assertIn(size, (2000, 3072))
            self.assertLessEqual(offset + size, 4 * size)
            reads.append((size, offset))
            return original(fd, size, offset)

        with patch.object(continuous.os, 'pread', bounded):
            tape = self.tape()
            before = emit(tape, 2, 3)
        self.assertEqual(reads, [(3072, 3 * 3072), (2000, 3 * 2000)])
        self.items[3] = None
        self.words[3] = None
        self.meta()
        # Files that end immediately before the excluded tail also work.
        (self.root / 'train.rgb').write_bytes(b''.join(self.images[:4]))
        (self.root / 'train.pcm').write_bytes(b''.join(self.samples[:4]))
        again = self.tape()
        self.assertEqual(again.digest, tape.digest)
        self.assertEqual(emit(again, 2, 3), before)
        self.words[0]['av'][0] = 'changed'
        self.meta()
        self.assertNotEqual(self.tape().digest, tape.digest)

    def test_bounds_and_alignment(self):
        tape = self.tape()
        for start, stop in [(-1, 2), (2, 2), (2, 1), (0, 4), (False, 2)]:
            with self.assertRaises(ValueError):
                emit(tape, start, stop)
        for count, frames in [(0, 0), (3, 3), (3, 5), (1601, 1601), (3, 647512)]:
            with self.assertRaises(ValueError):
                self.tape(count, frames)
        for change in [dict(first=1), dict(first=3), dict(frames=0), dict(frames=True),
                       dict(id='mismatch')]:
            row = self.items[1]
            self.items[1] = dict(row, **change)
            self.meta()
            with self.assertRaises(ValueError):
                self.tape()
            self.items[1] = row
        self.items[2]['id'] = self.words[2]['id'] = 'one'
        self.meta()
        with self.assertRaises(ValueError):
            self.tape()

    def test_only_prefix_is_parsed(self):
        self.words[0]['av'][1] = 'not a delimiter } ] " { \\'
        self.captions.write_bytes(
            b'{"metadata":{"clips":[]},"clips":' + json.dumps(self.words[:3]).encode()[:-1]
            + b',\xffunread')
        self.index.write_bytes(json.dumps(self.items[:3]).encode()[:-1] + b',\xffunread')
        self.assertEqual(self.tape().captions[0], self.words[0]['av'][1].encode())

    def test_reject_symlinks_and_short_media(self):
        tape = self.tape()
        for path in (self.index, self.captions, self.root / 'train.rgb', self.root / 'train.pcm'):
            real = path.with_suffix('.bak')
            path.rename(real)
            path.symlink_to(real.name)
            with self.assertRaises(ValueError):
                self.tape()
            path.unlink()
            real.rename(path)
        (self.root / 'train.pcm').write_bytes(b''.join(self.samples[:4])[:-1])
        with self.assertRaises(ValueError):
            self.tape()
        with self.assertRaises(ValueError):
            emit(tape)


if __name__ == '__main__':
    unittest.main()
