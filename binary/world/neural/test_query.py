"""CPU fixtures for local inference. No model, real clip or download required."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

if __package__:
    from . import data, guard, query
else:
    import data, guard, query


class Queries(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=guard.RUNS)
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        self.args = SimpleNamespace(clip=root, run=root/'training', noise=root/'noise.so',
                                    out=root/'preview', arm='enhanced', start=3, horizon=8)
        (root/'clip.rgb').write_bytes(np.arange(20, dtype=np.uint8).repeat(3072).tobytes())
        (root/'clip.pcm').write_bytes(np.arange(20, dtype='<i2').repeat(1000).tobytes())

    def tape(self):
        # Two training records, then a forbidden third record.
        rows = [dict(id=i, first=i*32, frames=32) for i in range(3)]
        captions = [dict(id=i, av=['reserved', s]) for i, s in
                    enumerate(['one', 'two', 'excluded'])]
        root = self.root
        index, words = root/'index.json', root/'words.json'
        index.write_text(json.dumps(rows))
        words.write_text(json.dumps(captions))
        (root/'train.rgb').write_bytes(np.arange(96, dtype=np.uint8).repeat(3072).tobytes())
        (root/'train.pcm').write_bytes(np.arange(96, dtype='<i2').repeat(1000).tobytes())
        original = data.continuous.Tape
        with patch.object(data, 'CUTS', (1, 2)), patch.object(
                data.continuous, 'Tape',
                side_effect=lambda *a, **kw: original(*a, **kw, count=3, frames=96)):
            return data.Tape(root, index, words)

    def test_exact_observations(self):
        with patch.object(os, 'pread', wraps=os.pread) as read:
            x, s, t, h = query.visible(self.root, 3, 8)
        self.assertEqual([c.args[1:] for c in read.call_args_list],
                         [(16*3072, 3*3072), (16*2000, 3*2000)])
        self.assertEqual(x.shape, (1, 16, 3, 32, 32))
        self.assertEqual(s.shape, (1, 16, 1000))
        np.testing.assert_allclose((x[0, :, 0, 0, 0]+1)*127.5, np.arange(3, 19), atol=1e-5)
        np.testing.assert_array_equal(s[0, :, 0]*32768, np.arange(3, 19))
        self.assertFalse(t.any())
        self.assertEqual(h.tolist(), [8])
        with self.assertRaises(ValueError):
            query.visible(self.root, 5, 8)
        with self.assertRaises(RuntimeError):
            query.visible(self.root, -1, 8)
        with self.assertRaises(RuntimeError):
            query.visible(self.root, 0, 3)

    def test_file_decoder_is_local_and_bounded(self):
        with patch.object(query.subprocess, 'run', side_effect=[
                SimpleNamespace(stdout=bytes(16*3072)), SimpleNamespace(stdout=bytes(16*2000))
        ]) as decoder:
            query.visible(self.root/'clip.rgb', 12, 1)
        for call in decoder.call_args_list:
            cmd, = call.args
            self.assertEqual(cmd[cmd.index('-protocol_whitelist')+1], 'file,pipe')
            self.assertEqual(cmd[cmd.index('-i')+1], 'file:/proc/self/fd/0')
            self.assertEqual(cmd[cmd.index('-ss')+1], '1.5')
            self.assertEqual(cmd[cmd.index('-t')+1], '2.0')
            self.assertEqual(cmd[-1], 'pipe:1')
            self.assertEqual(call.kwargs['stderr'], query.subprocess.DEVNULL)

    def test_forecast_then_training_only_retrieval(self):
        tape, arm = self.tape(), Mock()
        pred = np.zeros((1, 3, 128), np.float32)
        pred[:, :, 0] = 1
        arm.forecast.return_value = pred, np.array([[2, 2]])
        arm.tensors.side_effect = lambda batch: batch
        target = np.zeros((2, 3, 128), np.float32)
        target[0, :2, 0] = 1
        target[1, :2, 1] = 2
        target[0, 2, 1] = 1
        target[1, 2, 0] = 2
        packets = arm.model.target.packets
        packets.return_value.detach.return_value.cpu.return_value.numpy.return_value = target
        with patch.object(tape, 'read', wraps=tape.read) as read:
            query.query(self.args, tape, arm, 2)
            self.assertEqual([c.args[0] for c in read.call_args_list], [0, 1, 0])
        self.assertEqual(arm.forecast.call_count, 1)
        self.assertEqual(len(arm.forecast.call_args.args[0]), 4)
        self.assertFalse(arm.forecast.call_args.args[0][2].any())
        np.testing.assert_array_equal(packets.call_args.args[1][:, 0]*32768, [23, 55])
        out = self.args.out
        self.assertEqual(out.stat().st_mode & 0o077, 0)
        np.testing.assert_array_equal(np.load(out/'prediction.npy', allow_pickle=False), pred[0])
        self.assertEqual((out/'caption.txt').read_text(), 'two')
        self.assertEqual((out/'image.ppm').read_bytes(), b'P6\n32 32\n255\n'+bytes([23])*3072)
        self.assertTrue((out/'frames.ppm').read_bytes().endswith(bytes([30])*96))
        with wave.open(str(out/'sound.wav')) as wav:
            self.assertEqual((wav.getframerate(), wav.getnframes()), (8000, 8000))
            np.testing.assert_array_equal(np.frombuffer(wav.readframes(8000), '<i2')[::1000],
                                          np.arange(23, 31))
        summary = json.loads((out/'summary.json').read_text())
        self.assertEqual(summary['gallery_records'], 2)
        self.assertEqual(summary['caption_cosine'], 1.)
        with self.assertRaises(RuntimeError):
            query.query(self.args, tape, arm, 2)
        self.assertEqual(arm.forecast.call_count, 1)
        with self.assertRaises(RuntimeError):
            query._private(guard.RUNS/'..'/'escape')
        link = self.root/'link'
        link.symlink_to(self.root)
        with self.assertRaises(RuntimeError):
            query._private(link/'out')

    def test_verify_before_load(self):
        tape, args = self.tape(), self.args
        args.run.mkdir(mode=0o700)
        (args.run/'lock').touch()
        args.noise.write_bytes(b'noise')
        path = args.run/'model-000003.pt'
        path.write_bytes(b'verified')
        state = dict(status='complete', generation=3, cursor=dict(updates=[8, 8]),
                     identity=dict(pin='pin', tape='train:eval:'+guard._digest(args.noise)),
                     digest=guard._digest(path))
        (args.run/'current.json').write_text(json.dumps(state))
        arm = dict(stats=dict(updates=8))
        load = Mock(return_value=dict(arms=[None, arm], train_count=2, pin='pin',
                                      training_digest=tape.digest))
        self.assertEqual(query.checkpoint(args, tape, load), (arm, 2))
        self.assertEqual(path.read_bytes(), b'verified')
        with self.assertRaises(RuntimeError):
            query.checkpoint(args, SimpleNamespace(digest='different'), load)
        load.reset_mock()
        args.noise.write_bytes(b'changed')
        with self.assertRaises(RuntimeError):
            query.checkpoint(args, tape, load)
        args.noise.write_bytes(b'noise')
        path.write_bytes(b'corrupt')
        with self.assertRaises(RuntimeError):
            query.checkpoint(args, tape, load)
        load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
