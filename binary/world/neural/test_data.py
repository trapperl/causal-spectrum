"""Hand-built packets only. No external data or training dependencies."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import data
else:
    import data


class Samples(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir='.')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index, self.words = self.root/'frames.json', self.root/'words.json'
        self.rows = [dict(id=i, first=i, frames=1) for i in range(1600)]
        self.words_data = [dict(id=i, av=['prior', '']) for i in range(1600)]
        self.words_data[0]['av'] = ['prior', 'a' * 300]
        self.words_data[128]['av'] = ['a' * 300, 'middle']
        self.words_data[1200]['av'] = ['middle', 'middle', '\0雪']
        self.store()
        rgb = np.arange(1601).astype(np.uint8)
        pcm = np.arange(1601, dtype='<i2') - 800
        (self.root/'train.rgb').write_bytes(np.repeat(rgb, 3072).tobytes())
        (self.root/'train.pcm').write_bytes(np.repeat(pcm, 1000).tobytes())

    def store(self):
        for path, values in [(self.index, self.rows), (self.words, self.words_data)]:
            path.write_bytes(json.dumps(values).encode()[:-1] + b',\xffexcluded')

    def tape(self):
        # Keep the real 128/1200/1600 boundaries, shrink only frames per source.
        original = data.continuous.Tape
        with patch.object(data.continuous, 'Tape',
                          side_effect=lambda *a, **kw: original(*a, **kw, frames=1600)):
            return data.Tape(self.root, self.index, self.words)

    def test_caption_isolation_and_text(self):
        tape = self.tape()
        self.assertEqual(tape.captions[0], b'a' * 300)
        self.assertEqual(tape.captions[128], b'middle')
        self.assertEqual(tape.captions[1200], '\0雪'.encode())
        self.assertTrue(np.all(tape.read(0)[2] == 98))
        text = tape.read(1200)[2]
        self.assertEqual(text.dtype, np.int64)
        self.assertEqual(text.tolist(), [1, 233+1, 155+1, 170+1] + [0]*252)
        self.assertFalse(np.any(tape.read(1)[2]))
        self.words_data[1200]['av'] = ['changed', 'changed too']
        self.store()
        other = self.tape()
        self.assertEqual(other.captions[:1200], tape.captions[:1200])
        self.assertNotEqual(tape.digest, other.digest)

    def test_exact_bounds_and_identity(self):
        tape = self.tape()
        with patch.object(os, 'pread', wraps=os.pread) as read:
            rgb, pcm, _ = tape.read(np.int64(1599))
        self.assertEqual([c.args[1:] for c in read.call_args_list],
                         [(3072, 1599 * 3072), (2000, 1599 * 2000)])
        self.assertEqual(rgb.shape, (1, 32, 32, 3))
        self.assertEqual(pcm.shape, (1, 1000))
        self.assertTrue(np.all(rgb == 1599 % 256))
        self.assertTrue(np.all(pcm == 799))
        for i in (-1, 1600, 0.5, True, np.uint64(2**64 - 1)):
            with self.assertRaises(ValueError):
                tape.read(i)
        with patch.object(os, 'pread', return_value=b''), self.assertRaises(ValueError):
            tape.read(1)
        (self.root/'train.pcm').write_bytes(bytes(1601 * 2000))
        with self.assertRaises(ValueError):
            tape.read(1)
        self.assertNotEqual(tape.digest, self.tape().digest)

    def test_alignment(self):
        rgb = np.zeros((36, 32, 32, 3), np.uint8)
        rgb[:, :, :, 0] = np.arange(36)[:, None, None]
        rgb[:, :, :, 1] = 255
        pcm = np.tile(np.arange(36, dtype=np.int16)[:, None], (1, 1000))
        pcm[:, -1] = -32768
        rec = (rgb, pcm, np.arange(256, dtype=np.int64))
        starts, horizons = np.arange(4), np.array([1, 4, 8, 16])
        images, sounds, texts, h, future, audio = data.windows(rec, starts, horizons)
        self.assertEqual(images.shape, (4, 16, 3, 32, 32))
        self.assertEqual(sounds.shape, (4, 16, 1000))
        self.assertEqual(texts.shape, (4, 256))
        self.assertEqual(h.shape, (4,))
        self.assertEqual(future.shape, (4, 3, 32, 32))
        self.assertEqual(audio.shape, (4, 1000))
        for x in images, sounds, future, audio:
            self.assertEqual(x.dtype, np.float32)
            self.assertTrue(x.flags.c_contiguous)
            self.assertTrue(np.all((-1 <= x) & (x <= 1)))
        self.assertTrue(np.array_equal(h, horizons))
        self.assertTrue(np.array_equal(texts[2], rec[2]))
        self.assertTrue(np.all(images[:, :, 1] == 1) and np.all(sounds[:, :, -1] == -1))
        for i in starts:
            np.testing.assert_allclose(sounds[i, :, 0] * 32768, np.arange(i, i+16))
            target = i + 15 + h[i]
            self.assertEqual(audio[i, 0] * 32768, target)
            self.assertAlmostEqual(float((future[i, 0, 0, 0] + 1) * 127.5), target, places=5)
        before = data.windows(rec, [0], [1])
        rgb[16] = 42
        pcm[16] = 1234
        after = data.windows(rec, [0], [1])
        for a, b in zip(before[:4], after[:4]):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(before[4], after[4]))
        self.assertFalse(np.array_equal(before[5], after[5]))
        for s, h in [([5], [16]), ([-1], [1]), ([0.0], [1]), ([0], [3]),
                     ([2**64-1], [1]), ([0], [2**64-1]), ([], []), ([0], [1, 4])]:
            with self.assertRaises(ValueError):
                data.windows(rec, s, h)


if __name__ == '__main__':
    unittest.main()
