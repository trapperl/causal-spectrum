"""Synthetic 177 download and checked 179–180 handoffs through the real writers."""
from contextlib import chdir
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from ..qwen177 import guard as prior, source
from ..qwen179 import guard as earlier
from ..qwen180 import guard as previous
from . import guard


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.pin = "d"*40
        guard.SOURCE.mkdir(parents=True)
        done = prior.Job(guard.SOURCE, "download", guard.SOURCE_PIN, {})
        try:
            done.m.update(license_check=True, shards=17, tensor_bytes=source.TENSOR_BYTES)
            done.save("complete")
        finally:
            done.close()
        self.manifest = guard.SOURCE / "source" / "manifest.json"
        self.manifest.parent.mkdir()
        files = {k: [1, "0"*40] for k in source.FILES}
        for name in source.SHARDS:
            files[name] = [source.TENSOR_BYTES//17 + 1, "1"*64]
        self.manifest.write_text(json.dumps(dict(files=files, revision=source.REVISION,
                                                 model=source.MODEL)))
        for module in (earlier, previous, guard):
            self.enterContext(patch.object(module, "versions", return_value={}))
        trials = [dict(suffix_layers=n, cut=k, layout=layout, sample=sample, fitter=method,
                       bf16={}, against_bf16_original={})
                  for n in (1, 64)
                  for k in ((1, 8, 128, 1024) if n == 1 else (1024, 24064))
                  for layout in ("fold", "padded") for sample in ("fresh", "familiar")
                  for method in (("delete", "179", "180") if n == 1 else ("delete", "180"))]
        with patch.object(guard.time, "monotonic", return_value=100.) as clock:
            for module, pin, seconds, rows in ((earlier, previous.PREVIOUS_PIN, 177., [{}]*12),
                                               (previous, guard.PIN180, 565., trials)):
                j = module.Job(module.OUT, pin, quick=True)
                try:
                    j.m["quick"] = dict(replay_exact=True, trials=rows)
                    clock.return_value += seconds
                    j.save("checked")
                finally:
                    j.close()

    def job(self):
        j = guard.Job(guard.OUT, self.pin)
        self.addCleanup(j.close)
        return j

    def snapshot(self):
        return {f: f.read_bytes() for f in Path("runs").rglob("*") if f.is_file()}

    def test_checked_once_read_only_ancestors(self):
        old = self.snapshot()
        j = self.job()
        j.stage("check")
        self.assertEqual(j.m["prior_s"], 742.)
        for status in ("paused", "complete"):
            with self.assertRaises(ValueError):
                j.save(status)
        j.private["collisions"] = [1, 3]
        j.save("checked")
        with self.assertRaises(ValueError):
            j.save()
        j.close()
        state = guard.load_state(guard.OUT)
        self.assertEqual(state["metrics"]["status"], "checked")
        self.assertFalse(set(state["private"]).intersection(state["metrics"]))
        with self.assertRaises(FileExistsError):
            self.job()
        self.assertEqual(old, {p: p.read_bytes() for p in old})

    def test_receipt_chain(self):
        valid = self.snapshot()
        for path, changes in (
                (guard.CHECK179, dict(disk_bytes=10)),
                (guard.CHECK180, dict(pin="1"*40)),
                (guard.CHECK180, dict(status="paused")),
                (guard.CHECK180, dict(prior_s=0.)),
                (guard.CHECK180, dict(elapsed_s=1.)),
                (guard.CHECK180, dict(quick_s=0., elapsed_s=0.)),
                (guard.CHECK180, dict(quick=dict(replay_exact=False))),
                (guard.CHECK180, dict(quick=dict(replay_exact=True, trials=[])))):
            with self.subTest(path=path, keys=list(changes)):
                data = guard.load_state(path)
                data["metrics"].update(changes)
                state = dict(data=data, sha256=sha256(prior._encode(data)).hexdigest())
                (path / "run.json").write_bytes(prior._encode(state))
                (path / "run-metrics.json").write_bytes(prior._encode(data["metrics"]))
                with self.assertRaises(ValueError):
                    self.job()
                self.assertFalse(guard.OUT.exists())
                for f, body in valid.items():
                    if f.parent == path:
                        f.write_bytes(body)
        for p in (self.manifest, guard.CHECK180 / "run-metrics.json"):
            p.write_bytes(valid[p] + b" ")
            with self.assertRaises(ValueError):
                self.job()
            p.write_bytes(valid[p])
        self.assertEqual(self.snapshot(), valid)

    def test_no_offline_source_or_178_or_links(self):
        for p in (guard.SOURCE / "run.json", Path("runs/178-fold")):
            p.touch()
            with self.assertRaises(ValueError):
                self.job()
            p.unlink()
        guard.OUT.symlink_to(guard.SOURCE.resolve(), target_is_directory=True)
        with self.assertRaises(ValueError):
            self.job()
        guard.OUT.unlink()
        with self.assertRaises(ValueError):
            guard.Job(guard.CHECK180, self.pin)
        self.assertFalse(guard.OUT.exists())

    def test_clock_and_time_stop(self):
        with patch.object(guard.time, "monotonic", return_value=100.) as clock:
            j = self.job()
            self.assertEqual(guard.remaining(j), 1800.)
            with patch.object(guard, "LIMIT_S", 750):
                self.assertEqual(guard.remaining(j), 8.)
                clock.return_value += 8.
                with self.assertRaises(TimeoutError):
                    j.check()
            clock.return_value += 1792.
            with self.assertRaises(TimeoutError):
                j.save("checked")
            j.save("time_stop")
            j.close()
            self.assertEqual(guard.load_state(guard.OUT)["metrics"]["status"], "time_stop")
            with self.assertRaises(FileExistsError):
                self.job()

    def test_exclusive_source_and_read_locks(self):
        j = self.job()
        for p in (guard.SOURCE, guard.CHECK179, guard.CHECK180, guard.OUT):
            fd = os.open(p, os.O_DIRECTORY)
            try:
                with self.assertRaises(BlockingIOError):
                    mode = fcntl.LOCK_SH if p == guard.SOURCE else fcntl.LOCK_EX
                    fcntl.flock(fd, mode | fcntl.LOCK_NB)
            finally:
                os.close(fd)
        with self.assertRaises(BlockingIOError):
            self.job()
        j.save("inconclusive")
        j.close()
        with self.assertRaises(FileExistsError):
            self.job()

    def test_disk_and_host(self):
        j = self.job()
        used = sum(source.reserve(path) for path in
                   (guard.SOURCE, guard.CHECK179, guard.CHECK180, guard.OUT))
        with patch.object(source, "LIMIT", used + 5):
            self.assertEqual(guard.reserve(guard.OUT, 5), used)
            with self.assertRaises(ValueError):
                guard.reserve(guard.OUT, 6)
            with self.assertRaises(ValueError):
                j.save()
        with patch.object(prior, "HOST", 1), self.assertRaises(MemoryError):
            j.check()
        j.save("failed")
        j.close()
        with self.assertRaises(FileExistsError):
            self.job()

    def test_total_gpu_use_includes_non_allocator_memory(self):
        j = self.job()
        j.gpu = Mock()
        for name in ("max_memory_reserved", "max_memory_allocated", "memory_allocated",
                     "memory_reserved"):
            getattr(j.gpu, name).return_value = 0
        j.m["start_free"] = 21 * guard.GIB
        j.gpu.mem_get_info.return_value = (guard.GIB, 24*guard.GIB)
        j.check()
        self.assertEqual(j.m["peak_free_drop"], 20*guard.GIB)
        j.gpu.mem_get_info.return_value = (guard.GIB - 1, 24*guard.GIB)
        with self.assertRaises(MemoryError):
            j.check()

    def test_preflight_all_packages_and_cache(self):
        with patch.dict(os.environ, TRANSFORMERS_CACHE="wrong"), \
                patch.object(prior, "preflight") as parent, \
                patch.object(guard.subprocess, "check_output", return_value=b"") as git:
            guard.preflight(self.pin, guard.OUT)
            parent.assert_called_once_with(self.pin, guard.SOURCE)
            for n in range(177, 182):
                self.assertIn(Path(f"binary/world/qwen{n}/__init__.py"), git.call_args.args[0])
            self.assertNotIn("TRANSFORMERS_CACHE", os.environ)
            self.assertEqual(Path(os.environ["HF_HOME"]).parent, guard.OUT.resolve())
            self.assertEqual(Path(os.environ["TMPDIR"]), guard.OUT.resolve())
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            git.return_value = b"extra.py"
            with self.assertRaises(RuntimeError):
                guard.preflight(self.pin, guard.OUT)
