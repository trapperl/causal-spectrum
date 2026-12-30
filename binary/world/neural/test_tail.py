"""Synthetic local-only fixtures for the optional evaluation reader."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import data, tail
else:
    import data
    import tail


class Samples(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir='.')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index, self.words = self.root/'index.json', self.root/'captions.json'
        self.rgb, self.pcm = self.root/'train.rgb', self.root/'train.pcm'
        self.rows = [dict(id=i, first=i, frames=1) for i in range(1600)]
        self.rows.extend(dict(id=i, first=1600+(i-1600)*48, frames=48)
                         for i in range(1600, 1661))
        self.texts = [dict(id=i, av=['first', 'train']) for i in range(1661)]
        self.texts[1600]['av'] = [' \t', '雪\0', 'second']
        self.texts[1601]['av'] = [' ', '']
        self.texts[1660]['av'] = ['x'*300]
        self.store()
        self.frames = 1600+61*48
        for path, size, v in ((self.rgb, 3072, 13), (self.pcm, 2000, 255)):
            with path.open('wb') as dst:
                dst.seek(1600*size)
                dst.write(bytes([v])*48*size)
                dst.seek((self.frames-48)*size)
                dst.write(bytes([v])*48*size)
                dst.write(b'forbidden')
        # Keep the real recording counts. The synthetic training prefix
        # has only one frame per recording to avoid large local files.
        self.assertEqual(tail.BOUNDARY, 647511)
        self.assertEqual((tail.FIRST, tail.STOP), (1600, 1661))
        small = patch.object(tail, 'BOUNDARY', 1600)
        small.start()
        self.addCleanup(small.stop)
        self.tape = self.training()

    def store(self):
        self.limit = {}
        for path, rows in ((self.index, self.rows), (self.words, self.texts)):
            prefix = json.dumps(rows, ensure_ascii=False).encode()[:-1]
            if path == self.index:
                prefix = b'{"clips":' + prefix
            self.limit[path] = len(prefix)
            path.write_bytes(prefix+b',\xffexcluded')

    def training(self):
        original = data.continuous.Tape
        with patch.object(data.continuous, 'Tape',
                          side_effect=lambda *a, **kw: original(*a, **kw, frames=1600)):
            return data.Tape(self.root, self.index, self.words)

    def evaluation(self):
        return tail.Evaluation(self.tape, self.index, self.words)

    def test_reads(self):
        opens = {}
        original = data.continuous.ordinary

        @contextmanager
        def tracked(path):
            with original(path) as src:
                yield src
                opens[path] = src.tell()

        with patch.object(data.continuous, 'ordinary', tracked), patch.object(os, 'pread') as read:
            view = self.evaluation()
            read.assert_not_called()
        self.assertEqual(opens, {**self.limit, self.rgb: 0, self.pcm: 0})
        self.assertEqual((len(self.tape), len(view)), (1600, 61))
        self.assertEqual(len(view.digest), 64)
        for i, start in ((1600, 1600), (np.int64(1660), self.frames-48)):
            with patch.object(os, 'pread', wraps=os.pread) as read:
                rgb, pcm, text = view.read(i)
            self.assertEqual([c.args[1:] for c in read.call_args_list],
                             [(48*3072, start*3072), (48*2000, start*2000)])
            self.assertEqual((rgb.dtype, pcm.dtype, text.dtype), (np.uint8, np.int16, np.int64))
            self.assertTrue(np.all(rgb == 13) and np.all(pcm == -1))
            data.windows((rgb, pcm, text), [0, 24], [8, 8])
        self.assertTrue(np.all(text == ord('x')+1))
        self.assertEqual(view.read(1600)[2].tolist(), [234, 156, 171, 1] + [0]*252)
        self.assertFalse(view.read(1601)[2].any())
        self.assertEqual(view.read(1602)[2][:5].tolist(), [b+1 for b in b'first'])
        with self.assertRaises(ValueError):
            self.tape.read(1600)
        for i in (1599, 1661, -1, 1600., True, np.uint64(2**64-1)):
            with self.assertRaises(ValueError):
                view.read(i)

    def test_isolation(self):
        view = self.evaluation()
        self.texts[1602]['av'] = ['changed']
        self.store()
        self.assertEqual(self.training().digest, self.tape.digest)
        self.assertNotEqual(self.evaluation().digest, view.digest)
        self.texts[800]['id'] = self.rows[800]['id'] = 'altered'
        self.store()
        with self.assertRaises(ValueError):
            self.evaluation()
        self.texts[800]['id'] = self.rows[800]['id'] = 800
        self.texts[0]['av'].append('altered')
        self.store()
        with self.assertRaises(ValueError):
            self.evaluation()

    def test_rejections(self):
        for index, text in ((dict(first=1599), {}), (dict(first=1601), {}),
                            (dict(frames=500000), {}), (dict(id=0), dict(id=0)),
                            ({}, dict(id='1600')), ({}, dict(av=[None]))):
            row, words = self.rows[1600], self.texts[1600]
            self.rows[1600], self.texts[1600] = {**row, **index}, {**words, **text}
            self.store()
            with self.assertRaises(ValueError):
                self.evaluation()
            self.rows[1600], self.texts[1600] = row, words
        self.words.write_bytes(json.dumps(self.texts[:-1]).encode())
        with self.assertRaises(ValueError):
            self.evaluation()

    def test_media(self):
        view = self.evaluation()
        with patch.object(os, 'pread', return_value=b''), self.assertRaises(ValueError):
            view.read(1660)
        with self.pcm.open('ab') as out:
            out.write(b'changed')
        with self.assertRaises(ValueError):
            view.read(1600)
        with self.assertRaises(ValueError):
            self.evaluation()
        with self.pcm.open('r+b') as out:
            out.truncate(self.frames*2000-1)
        self.tape = self.training()
        with self.assertRaises(ValueError):
            self.evaluation()


if __name__ == '__main__':
    unittest.main()
