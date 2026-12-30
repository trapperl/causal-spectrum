"""Source isolation, byte masking, packet boundaries and an entirely synthetic clip."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

if __package__:
    from . import data175 as d, guard
else:
    import data175 as d
    import guard


class Data(unittest.TestCase):
    def setUp(self):
        guard.RUNS.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=guard.RUNS)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root/'private.jsonl'
        self.rows = [dict(id=j, split='train' if j < 2 else 'dev',
                          file=f'clip {j}.mkv') for j in range(3)]
        self.rows[0].update(caption='\0雪', start=3, ticks=55)
        self.rows[2].update(caption='\0雪', ticks=48)
        for row in self.rows:
            (self.root/row['file']).write_bytes(b'fixture')
        self.write()

    def write(self, rows=None):
        rows = self.rows if rows is None else rows
        self.manifest.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows),
                                 encoding='utf-8')

    @staticmethod
    def sample(n):
        rgb = np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None],
                              (n, 96, 96, 3))
        pcm = np.broadcast_to(np.arange(n, dtype=np.int16)[:, None], (n, 2000))
        return rgb, pcm

    def test_identity(self):
        with patch.object(d, '_decode', return_value=self.sample(55)) as decode:
            tape = d.Tape(self.manifest)
            self.assertEqual(len(tape), 3)
            self.assertEqual(tape.train_count, 2)
            self.assertEqual(tape.media_bytes, 21)
            self.assertEqual(tape.manifest, self.manifest)
            self.assertEqual(decode.call_count, 0)
            for i in [-1, 3, 0.0, True, np.uint64(2**64 - 1)]:
                with self.assertRaises(ValueError):
                    tape.read(i)
            text = tape.read(np.int64(0))[2]
            self.assertEqual(decode.call_args.args[1:], (3, 55, 55))
            self.assertEqual(text.tolist(), [1]+[b+1 for b in '雪'.encode()]+[0]*252)
            self.assertFalse(tape.read(1)[2].any())
            self.assertEqual(decode.call_args.args[1:], (0, 80, 55))
            self.rows[2]['caption'] = 'new dev text'
            self.write()
            other = d.Tape(self.manifest)
            self.assertNotEqual(other.digest, tape.digest)
            self.assertEqual(tape.captions[:2], other.captions[:2])
            (self.root/self.rows[0]['file']).write_bytes(b'changed fixture')
            with self.assertRaises(ValueError):
                other.read(0)
            self.assertNotEqual(other.digest, d.Tape(self.manifest).digest)
            self.assertEqual(decode.call_count, 2)

    def test_bad_inputs(self):
        (self.root/'link').symlink_to(self.root/self.rows[0]['file'])
        os.link(self.root/self.rows[0]['file'], self.root/'duplicate')
        for bad in (dict(id='0'), dict(file='duplicate'), dict(file='link'),
                    dict(file='../clip.mkv'), dict(file='/dev/null'), dict(file=self.manifest.name),
                    dict(start=-1), dict(ticks=54), dict(ticks=481), dict(caption=3),
                    dict(label='none'), dict(split='test'), dict(split='validation')):
            self.write([self.rows[0], {**self.rows[1], **bad}, self.rows[2]])
            with self.assertRaises(ValueError):
                d.Tape(self.manifest)
        for bad in (self.rows[:2], self.rows[2:], self.rows[::-1], []):
            self.write(bad)
            with self.assertRaises(ValueError):
                d.Tape(self.manifest)
        self.manifest.write_bytes(b'{"id":1,"id":2}\n')
        with self.assertRaises(ValueError):
            d.Tape(self.manifest)
        with self.assertRaises(ValueError):
            d.Tape(guard.ROOT/'index.jsonl')

    def test_window(self):
        rgb, pcm = self.sample(55)
        rec = rgb.copy(), pcm.copy(), np.arange(256, dtype=np.int64)
        starts, delays = [0, 1, 2, 23], [1, 4, 8, 16]
        x, s, words, h, y, a = d.windows(rec, starts, delays)
        self.assertEqual(x.shape, (4, 16, 3, 96, 96))
        self.assertEqual(s.shape, (4, 16, 2000))
        self.assertEqual(y.shape, (4, 3, 96, 96))
        self.assertEqual(a.shape, (4, 2000))
        for arr in (x, s, y, a):
            self.assertEqual(arr.dtype, np.float32)
            self.assertTrue(arr.flags.c_contiguous)
        np.testing.assert_array_equal(h, delays)
        np.testing.assert_array_equal(words[-1], rec[-1])
        np.testing.assert_array_equal(s[:, 0, 0]*32768, starts)
        target = np.add(starts, delays)+15
        np.testing.assert_array_equal(a[:, 0]*32768, target)
        np.testing.assert_allclose((y[:, 0, 0, 0]+1)*127.5, target, atol=1e-5)
        before = d.windows(rec, [0], [1])
        rec[0][16] = 100
        rec[1][16] = 32767
        after = d.windows(rec, [0], [1])
        for l, r in zip(before[:4], after[:4]):
            np.testing.assert_array_equal(l, r)
        self.assertFalse(np.array_equal(before[4], after[4]))
        self.assertFalse(np.array_equal(before[5], after[5]))
        for starts, h in (([24], [16]), ([-1], [1]), ([0], [3]), ([2**64-1], [1]),
                          ([0.0], [1]), ([0, 1], [1])):
            with self.assertRaises(ValueError):
                d.windows(rec, starts, h)

    def archive(self, kind=stat.S_IFREG, name=None, method=zipfile.ZIP_DEFLATED):
        target = self.root/'clips.zip'
        with zipfile.ZipFile(target, 'w') as out:
            for i, row in enumerate(self.rows):
                info = zipfile.ZipInfo(row['file'] if i or name is None else name)
                info.external_attr = ((stat.S_IFREG if i else kind) | 0o600) << 16
                out.writestr(info, (self.root/row['file']).read_bytes(), compress_type=method)
            out.writestr('excluded/tail.mkv', b'closed')
        return target

    def test_zip_selection_and_identity(self):
        for i, row in enumerate(self.rows):
            (self.root/row['file']).write_bytes(bytes([i]) * (300 << 10))
        archive = self.archive()
        before = set(self.root.iterdir())
        opened = []
        original = zipfile.ZipFile.open

        def opening(z, info):
            opened.append(info.filename)
            self.assertIn(info.filename, [r['file'] for r in self.rows[:2]])
            return original(z, info)

        def decode(src, start, ticks, minimum):
            self.assertTrue(src.seekable())
            self.assertEqual(src.tell(), 0)
            self.assertEqual(src.read(), bytes([0 if start else 1]) * (300 << 10))
            return self.sample(minimum)

        with patch.object(zipfile.ZipFile, 'open', opening), patch.object(d, '_decode', decode):
            tape = d.Tape(self.manifest, archive)
            self.assertFalse(opened)
            self.assertEqual(tape.media_bytes, archive.stat().st_size)
            self.assertTrue(all(row[1][:2] == (archive.stat().st_dev, archive.stat().st_ino)
                                for row in tape._rows))
            with ThreadPoolExecutor(max_workers=2) as pool:
                a, b = pool.map(tape.read, [0, 1])
            self.assertTrue(a[2].any() and not b[2].any())
        self.assertCountEqual(opened, [r['file'] for r in self.rows[:2]])
        self.assertEqual(set(self.root.iterdir()), before)
        archive.rename(self.root/'old.zip')
        self.archive()
        with self.assertRaises(ValueError):
            tape.read(0)
        self.assertNotEqual(d.Tape(self.manifest, archive).digest, tape.digest)

    def test_zip_reject_metadata(self):
        for mode in (stat.S_IFLNK, stat.S_IFDIR, stat.S_IFIFO):
            with self.assertRaises(ValueError):
                d.Tape(self.manifest, self.archive(mode))
        with self.assertRaises(ValueError):
            d.Tape(self.manifest, self.archive(method=zipfile.ZIP_BZIP2))
        normal = self.rows[0]['file']
        for name in ('sub/../clip.mkv', 'folder//clip.mkv', r'..\clip.mkv', '/abs.mkv',
                     'C:/clip.mkv', './clip.mkv'):
            archive = self.archive(name=name)
            self.write([{**self.rows[0], 'file': name}, *self.rows[1:]])
            with self.assertRaises(ValueError):
                d.Tape(self.manifest, archive)
        self.write()
        archive = self.archive()
        with patch.object(d, 'ZIP_MEMBER_LIMIT', 1), self.assertRaises(ValueError):
            d.Tape(self.manifest, archive)
        with self.assertWarns(UserWarning), zipfile.ZipFile(archive, 'a') as z:
            z.writestr(normal, b'ambiguous')
        with self.assertRaises(ValueError):
            d.Tape(self.manifest, archive)

    def test_zip_crc_before_decode(self):
        # Exercise the real ZIP checksum on a deliberately damaged fixture.
        archive = self.archive(method=zipfile.ZIP_STORED)
        raw = archive.read_bytes()
        archive.write_bytes(raw.replace(b'fixture', b'damaged', 1))
        with patch.object(d, '_decode', side_effect=AssertionError):
            tape = d.Tape(self.manifest, archive)
            with self.assertRaises(zipfile.BadZipFile):
                tape.read(0)

    @unittest.skipUnless(hasattr(os, 'memfd_create'), 'Linux memfd unavailable')
    def test_audio_boundary(self):
        # Write through FFmpeg's real PCM output descriptor. Simulate resampler
        # rounding deterministically, independent of the installed FFmpeg build.
        ticks = d.MIN_TRAIN
        video = bytes(ticks * d.FRAME)
        audio = np.arange(ticks * d.SAMPLES, dtype='<i2').tobytes()

        def decode(raw, frames=video, minimum=ticks):
            def run(cmd, *, pass_fds, **kwargs):
                self.assertEqual(cmd[-1], f'pipe:{pass_fds[0]}')
                self.assertEqual(os.write(pass_fds[0], raw), len(raw))
                return subprocess.CompletedProcess(cmd, 0, stdout=frames)

            with patch.object(d.subprocess, 'run', run):
                return d._decode(None, 0, ticks, minimum)

        for extra in (0, 1, 205, d.SAMPLES):
            with self.subTest(extra=extra):
                frames, sound = decode(audio + b'\\xff\\x7f' * extra)
                self.assertEqual(len(frames), ticks)
                self.assertEqual(sound.shape, (ticks, d.SAMPLES))
                self.assertEqual(sound.astype('<i2', copy=False).tobytes(), audio)

        # A short stream still limits the result. Never round up or pad.
        for raw, frames in ((audio[:-2], video), (audio, video[:-d.FRAME])):
            with self.assertRaises(ValueError):
                decode(raw, frames)
            rgb, pcm = decode(raw, frames, ticks-1)
            self.assertEqual((len(rgb), len(pcm)), (ticks-1, ticks-1))
        for raw, frames in ((audio+b'x', video), (audio, video[:-1]),
                            (audio, video+bytes(d.FRAME))):
            with self.assertRaises(ValueError):
                decode(raw, frames)

    @unittest.skipUnless(shutil.which('ffmpeg') and hasattr(os, 'memfd_create'),
                         'Linux FFmpeg integration unavailable')
    def test_local_clip(self):
        # RGB test pattern and a sample ramp. The ramp identifies time zero
        # and every 125 ms tick after an accurate seek.
        path = self.root/self.rows[0]['file']
        path.unlink()
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error',
                        '-f', 'lavfi', '-i', 'testsrc=size=128x96:rate=8:duration=8',
                        '-f', 'lavfi', '-i', 'aevalsrc=t/10:s=16000:d=8',
                        '-threads', '1', '-c:v', 'ffv1', '-c:a', 'pcm_s16le', str(path)],
                       check=True, timeout=30)
        tape = d.Tape(self.manifest)
        with patch.object(d.subprocess, 'run', wraps=subprocess.run) as run:
            rgb, pcm, _ = tape.read(0)
            self.assertEqual(run.call_count, 1)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index('-protocol_whitelist')+1], 'file,pipe')
            self.assertEqual(cmd[cmd.index('-i')+1], 'file:/proc/self/fd/0')
            self.assertNotIn(str(path), cmd)
        self.assertEqual(rgb.shape, (55, 96, 96, 3))
        self.assertEqual(pcm.shape, (55, 2000))
        np.testing.assert_allclose(pcm[:, 0], np.arange(3, 58)*32768/80, atol=1.)
        decoded = d.Tape(self.manifest, self.archive()).read(0)
        np.testing.assert_array_equal(decoded[0], rgb)
        np.testing.assert_array_equal(decoded[1], pcm)
        x, s, words, h = d.visible(path, 8)
        self.assertEqual(x.shape, (1, 16, 3, 96, 96))
        self.assertEqual(s.shape, (1, 16, 2000))
        self.assertFalse(words.any())
        self.assertEqual(h.tolist(), [8])
        np.testing.assert_allclose(s[0, :, 0]*32768, np.arange(16)*32768/80, atol=1.)
        self.rows[0].update(start=10)
        self.write()
        with self.assertRaises(ValueError):
            d.Tape(self.manifest).read(0)


if __name__ == '__main__':
    unittest.main()
