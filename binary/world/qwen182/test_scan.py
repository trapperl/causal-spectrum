"""Exercise CPU streaming, attachment to a read-only source and the hard stop."""
from contextlib import redirect_stderr
from importlib.util import find_spec
import io
import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import blocks, entropy, job, scan


class Record:
    def __init__(self):
        self.m, self.private = {}, {}

    def check(self):
        pass

    def stage(self, name):
        self.m["stage"] = name
        self.save()

    def save(self):
        json.dumps(self.m, allow_nan=False)
        json.dumps(self.private, allow_nan=False)


class SurveyTests(unittest.TestCase):
    def test_realistic_slices_once_aggregates_only(self):
        rng = np.random.default_rng(182)
        a = rng.integers(0, 65536, (384, 256), np.uint16)
        a.setflags(write=False)
        data = {"model.layers.0.mlp.up_proj.weight": a, "lm_head.weight": a,
                "model.norm.weight": np.arange(64, dtype=np.uint16)}
        seen = {key: [] for key in data}

        def read(key, start, stop):
            seen[key].extend(range(start, stop))
            return data[key][start:stop]

        rec = Record()
        with patch.object(scan, "BATCH_WORDS", 32768), patch.object(blocks, "PAGE", 256):
            scan.survey(rec, {k: x.shape for k, x in data.items()}, read, 127)
        for k in data:
            self.assertEqual(seen[k], list(range(len(data[k]))))
        self.assertEqual(rec.m["parameters_scanned"], sum(x.size for x in data.values()))
        self.assertEqual(rec.m["tensors_scanned"], 3)
        self.assertEqual(rec.m["bound"]["mixed_bytes_at_least"], 128)
        self.assertEqual(rec.m["bound"]["shortfall_at_least"], 1)
        expected = entropy.combine([entropy.summarize(entropy.histogram(x)) for x in data.values()])
        self.assertEqual(rec.m["entropy"], expected)
        self.assertEqual(len(rec.private["tensor_entropy"]), 3)
        self.assertEqual(set(rec.m["entropy_by_role"]), {"normalization", "up_proj", "output"})
        body = json.dumps(rec.m, allow_nan=False)
        for k in (*data, "tensor_entropy", "histogram", "pages", "keys"):
            self.assertNotIn(k, body)
        self.assertFalse(rec.m["gpu_used"])

    def test_bad_dtype_and_truncated_input(self):
        for matrix in (np.zeros((256, 256), np.float32), np.zeros((255, 256), np.uint16)):
            with self.assertRaises(ValueError):
                scan.survey(Record(), {"t": (256, 256)}, lambda *args: matrix, 100)

    def test_timeout_or_error_stops_without_retry(self):
        for exc in (TimeoutError(), RuntimeError("private details")):
            rec = Mock(start=10., finished=False, m=dict(prior_s=1145.))
            with patch.object(job.signal, "signal"), patch.object(job.signal, "setitimer") as timer, \
                    patch.object(job.time, "monotonic", return_value=15.), \
                    patch.object(job.scan, "run", side_effect=exc) as run:
                self.assertEqual(job.launch(rec, 50), 1)
                run.assert_called_once()
                self.assertEqual(timer.call_args_list[0].args, (signal.ITIMER_REAL, 45.))
                self.assertEqual(timer.call_args.args, (signal.ITIMER_REAL, 0))
                rec.save.assert_called_once_with("time_stop" if isinstance(exc, TimeoutError)
                                                 else "failed")
                self.assertNotIn("private", str(rec.m))
                rec.close.assert_called_once()

    def test_no_gpu_or_resume_mode(self):
        base = ["job", "--pin", "c"*40, "--out", "runs/182-scan"]
        for options in (["--seconds", "10"], ["--quick", "--seconds", "1801"],
                        ["--quick", "--seconds", "0"], ["--quick", "--seconds", "20", "--gpu"],
                        ["--quick", "--seconds", "30", "--continue"]):
            with patch("sys.argv", base+options), redirect_stderr(io.StringIO()), \
                    patch.object(job.guard, "preflight") as start, self.assertRaises(SystemExit):
                job.main()
            start.assert_not_called()


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "requires installed CPU reader")
class SourceTests(unittest.TestCase):
    def test_safetensors_bf16_bit_preserving_and_read_only(self):
        import torch
        from safetensors.torch import save_file

        words = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        matrix = torch.from_numpy(words.view(np.int16)).view(torch.bfloat16)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.safetensors"
            save_file({"w": matrix, "n": matrix[0].clone(), "bad": matrix.float()}, str(path))
            src = SimpleNamespace(path=path.parent, mapping=dict.fromkeys(("w", "n", "bad"), path.name))
            before = path.read_bytes()
            for name, start, stop, expected in (("n", 0, 256, words[0]),
                                                 ("w", 0, 128, words[:128]),
                                                 ("w", 128, 256, words[128:])):
                got = scan.read_slice(src, name, start, stop)
                self.assertFalse(got.flags.writeable)
                np.testing.assert_array_equal(got, expected)
            with self.assertRaises(ValueError):
                scan.read_slice(src, "bad", 0, 128)
            self.assertEqual(before, path.read_bytes())
