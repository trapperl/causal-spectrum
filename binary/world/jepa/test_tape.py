"""Disposable byte fixtures. No prepared data or trained model needed."""
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import tape
else:
    import tape


def wire(caption, frames):
    return (b'B' + struct.pack('<I', len(caption)) + caption +
            struct.pack('<I', len(frames)) + b''.join(frames) + b'E')


def render(data, first=0, end=3):
    out = io.BytesIO()
    tape.emit(data, first, end, out)
    return out.getvalue()


class Adapter(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir='.')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / 'source.json'
        self.words = self.root / 'words.json'
        self.rows = [
            dict(id='a', first=0, frames=2),
            dict(id='b', first=2, frames=1),
            dict(id='c', first=3, frames=1),
        ]
        self.clips = [
            dict(id='a', av=['first', 'old', '雪']),
            dict(id='b', av=['old', '雪', 'BE']),
            dict(id='c', av=['last', 'first', 'BE']),
        ]
        self.metadata()
        rgb = [bytes([i + 1]) * 3072 for i in range(5)]
        pcm = [bytes([i + 5]) * 2000 for i in range(5)]
        (self.root / 'train.rgb').write_bytes(b''.join(rgb))
        (self.root / 'train.pcm').write_bytes(b''.join(pcm))
        self.frames = [r + s for r, s in zip(rgb, pcm)]
        self.args = ['--tape', str(self.root), '--index', str(self.index),
                     '--captions', str(self.words)]

    def metadata(self):
        # A read into the excluded metadata would fail decoding.
        for path, items in [(self.index, self.rows), (self.words, self.clips)]:
            data = json.dumps(dict(clips=items)).encode()
            path.write_bytes(data[:-2] + b',\xffunread')

    def source(self):
        return tape.continuous.Tape(self.root, self.index, self.words, count=3, frames=4)

    def test_order_and_identical_selection_across_splits(self):
        data = self.source()
        expected = [wire('雪'.encode(), self.frames[:2]), wire(b'BE', self.frames[2:3]),
                    wire(b'', self.frames[3:4])]
        self.assertEqual(render(data), b''.join(expected))
        for i, row in enumerate(expected):
            self.assertEqual(render(self.source(), i, i + 1), row)
        self.assertEqual(render(data, 0, 2) + render(data, 2, 3), render(data))

    def test_cli_and_bounded_frame_reads(self):
        data = self.source()
        out = io.BytesIO()
        with patch.object(tape.continuous, 'Tape', return_value=data) as build, \
             patch.object(os, 'pread', wraps=os.pread) as read:
            tape.main(self.args + ['--start', '1', '--stop', '2'], out)
        build.assert_called_once_with(self.root, self.index, self.words, caption_cuts=(512, 1200))
        self.assertEqual([c.args[1:] for c in read.call_args_list], [(3072, 6144), (2000, 4000)])
        self.assertEqual(out.getvalue(), wire(b'BE', self.frames[2:3]))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            tape.main(self.args + ['--start', '1599', '--stop', '1601'], io.BytesIO())

    def test_no_later_caption_changes_an_earlier_split(self):
        def split():
            return tape.continuous.Tape(self.root, self.index, self.words,
                                        count=3, frames=4, caption_cuts=(1, 2))
        before = split()
        self.assertEqual(before.captions, [b'old', '雪'.encode(), b'BE'])
        self.clips[2]['av'] = ['雪', 'old', 'first', 'different']
        self.metadata()
        after = split()
        self.assertEqual(render(before, 0, 2), render(after, 0, 2))
        self.assertEqual(after.captions[-1], b'different')
        self.clips[1]['av'] = ['x', 'y']
        self.metadata()
        self.assertEqual(render(before, 0, 1), render(split(), 0, 1))

    def test_bad_ranges_and_short_io(self):
        data = self.source()
        for a, b in [(-1, 1), (0, 4), (0, 0), (2, 1), (True, 2)]:
            with self.assertRaises(ValueError):
                render(data, a, b)
        with patch.object(os, 'pread', return_value=b'short'), self.assertRaises(ValueError):
            render(data)
        out = io.BytesIO()
        with patch.object(out, 'write', return_value=0), self.assertRaises(ValueError):
            tape.emit(data, 0, 3, out)
        data.ends[-1] = 647512
        with self.assertRaises(ValueError):
            render(data)
        (self.root / 'train.pcm').write_bytes(b'\0' * 7999)
        with self.assertRaises(ValueError):
            self.source()

    def test_caption_bound_and_duplicate_id(self):
        self.clips[0]['av'] = ['old', 'ü' * 257]
        self.metadata()
        with self.assertRaises(ValueError):
            render(self.source())
        self.rows[1]['id'] = self.clips[1]['id'] = 'a'
        self.metadata()
        with self.assertRaises(ValueError):
            self.source()


if __name__ == '__main__':
    unittest.main()
