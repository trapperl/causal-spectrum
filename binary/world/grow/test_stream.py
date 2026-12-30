"""Hand-made protocol fixtures only. No corpus or trained model needed."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
import wave

if __package__:
    from . import stream
else:
    import stream


def pipe(*args, data=b''):
    out = io.BytesIO()
    stream.main(args, io.BytesIO(data), out)
    return out.getvalue()


def payload(tag, stride, data):
    return tag + struct.pack('<II', stride, len(data)) + data


class Stream(unittest.TestCase):
    def reject(self, *args, data=b''):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
            pipe(*args, data=data)
        self.assertEqual(e.exception.code, 2)

    def test_literal_open_and_continue(self):
        start = pipe('pack', '--open', '--text', '雪')
        tail = pipe('pack', '--continue', '--raw', '-', data=bytes(range(256)))
        self.assertEqual(start, b'B' + payload(b'T', 1, '雪'.encode()))
        self.assertEqual(tail, payload(b'R', 1, bytes(range(256))) + b'E')
        self.assertEqual(start + tail, pipe('pack', '--text', '雪', '--raw', '-',
                                            data=bytes(range(256))))
        self.assertEqual(pipe('pack', '--open', '--continue', '--text-file', '-', data=b'  \r\n'),
                         payload(b'T', 1, b'  \r\n'))

    def test_image_delimiter_and_order(self):
        rgb = b'# \n\t\xff\x00'
        ppm = b'P6\n# camera\n2 1\n255\n' + rgb
        self.assertEqual(pipe('pack', '--image', '-', data=ppm), b'B' + payload(b'I', 6, rgb) + b'E')
        self.assertEqual(pipe('ppm', '2', '1', data=rgb), b'P6\n2 1\n255\n' + rgb)
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            path = Path(tmp) / 'arbitrary.ppm'
            path.write_bytes(ppm)
            got = pipe('pack', '--text', 'A', '--image', str(path), '--text', 'B')
            self.assertEqual(got, b'B' + payload(b'T', 1, b'A') + payload(b'I', 6, rgb)
                             + payload(b'T', 1, b'B') + b'E')

    def test_stereo_wav_roundtrip(self):
        pcm = struct.pack('<hhhh', -32768, 0, 222, 32767)
        wav = pipe('wav', '44100', '2', '2', data=pcm)
        with wave.open(io.BytesIO(wav), 'rb') as w:
            self.assertEqual((w.getnchannels(), w.getframerate(), w.getnframes()), (2, 44100, 2))
            self.assertEqual(w.readframes(2), pcm)
        self.assertEqual(pipe('pack', '--sound', '-', data=wav), b'B' + payload(b'S', 4, pcm) + b'E')
        self.reject('pack', '--sound', '-', data=wav[:-1])
        self.reject('pack', '--sound', '-', data=wav[:34] + b'\x08\x00' + wav[36:])

    def test_malformed(self):
        self.reject('pack')
        self.reject('pack', '--text-file', '-', '--raw', '-')
        for data in (b'P3\n1 1 255\nabc', b'P6\n1 1 255\nab', b'P6\n1 1 255\nabcd',
                     b'P6\n1 1 65535\nabcdef', b'P6 # unterminated'):
            self.reject('pack', '--image', '-', data=data)
        self.reject('ppm', '1', '1', data=b'abcde')
        self.reject('wav', '8000', '1', '2', data=b'\x00')

    def test_training_only_rotation_and_absolute_ranges(self):
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            d = Path(tmp)
            clips = [dict(id='hidden', av=['xyz', 'other'], a=['a'], v=['v']),
                     dict(id='also hidden', av=['two']), dict(id='third', av=[])]
            (d / 'train.json').write_text(json.dumps(dict(clips=clips)), encoding='utf-8')
            frames = [bytes([10+i]) * 6912 for i in range(8)]
            samples = [bytes([20+i]) * 16000 for i in range(8)]
            body = b''.join(frames + samples)
            tape = d / 'train.bin'
            tape.write_bytes((b'\1' + body) * 2 + b'\0' + body)
            images = [payload(b'I', 144, f) for f in frames]
            audio = [payload(b'S', 2, s) for s in samples]
            ist = b''.join(i+s for i,s in zip(images, audio))
            tsi = b''.join(s+i for i,s in zip(images, audio))
            full = pipe('av', tmp)
            first = b'B' + ist + payload(b'T', 1, b'xyz') + b'E'
            second = b'B' + payload(b'T', 1, b'two') + tsi + b'E'
            third = b'B' + b''.join(images) + b'E'
            self.assertEqual(full, first + second + third)
            self.assertEqual(pipe('av', tmp, '--stop', '1'), first)
            self.assertEqual(pipe('av', tmp, '--start', '1'), second + third)
            self.assertEqual(pipe('av', tmp, '--order', 'SIT', '--stop', '1'),
                             b'B' + tsi + payload(b'T', 1, b'xyz') + b'E')
            self.reject('av', tmp, '--start', '-1')
            self.reject('av', tmp, '--stop', '4')
            tape.write_bytes(b'\1')
            self.reject('av', tmp)


if __name__ == '__main__':
    unittest.main()
