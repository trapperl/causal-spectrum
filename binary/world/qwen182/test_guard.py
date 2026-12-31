"""Synthetic receipt chain through the real 177, 179, 180 and 181 writers."""
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from ..qwen177 import guard as prior, source
from ..qwen181 import guard as previous, test_guard as fixtures
from ..qwen181.engine import NAMES, PATHS
from ..qwen181.shared import RANK, payload
from . import guard


class GuardTests(unittest.TestCase):
    def setUp(self):
        # Isolated synthetic download, manifest, 179 and 180 receipts.
        base = fixtures.GuardTests()
        self.addCleanup(base.doCleanups)
        base.setUp()
        self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        self.enterContext(patch.object(guard, "versions", return_value={}))
        self.pin = "e"*40
        group = dict(empty_rows=0, empty_columns=0, walk=dict(supported=True),
                     svd=dict(supported=True))
        fit = dict({k: group for k in NAMES}, bytes_per_arm=payload()[1] // 64)
        rows = {a+"_"+p: dict(prefixes=256, tv_vetoes=1) for a, p in PATHS}
        masks = {k: [1] for k in rows}
        with patch.object(guard.time, "monotonic", return_value=100.) as clock:
            j = previous.Job(previous.OUT, guard.PIN181)
            try:
                j.m.update(cached_replay=True, stream_replay=True, gpu_parity=True, rank=RANK,
                           fits={str(i): fit for i in range(64)}, streamed_layers=64,
                           discovery_rows=2048, scored_sites=256, final=dict(rows=rows),
                           whole=dict(rows=rows), streamed_factor_bytes_per_arm=payload()[1])
                j.private["conflicts"] = dict(final=masks, whole=masks)
                clock.return_value += 403.
                j.save("checked")
            finally:
                j.close()

    def job(self):
        j = guard.Job(guard.OUT, self.pin)
        self.addCleanup(j.close)
        return j

    def test_protect_earlier_files_and_private_receipts(self):
        original = {p: p.read_bytes() for p in Path("runs").rglob("*") if p.is_file()}
        j = self.job()
        self.assertEqual(j.m["prior_s"], 1145.)
        self.assertFalse(hasattr(j, "start_cuda"))
        j.stage("fixture")
        for status in ("paused", "complete"):
            with self.assertRaises(ValueError):
                j.save(status)
        j.save("checked")
        with self.assertRaises(ValueError):
            j.save()
        j.close()
        with self.assertRaises(FileExistsError):
            self.job()
        state = guard.load_state(guard.OUT)
        self.assertEqual(state["metrics"]["status"], "checked")
        self.assertIn("receipt181", state["private"])
        self.assertFalse(set(state["private"]).intersection(state["metrics"]))
        self.assertEqual(original, {p: p.read_bytes() for p in original})

    def test_earlier_receipt_integrity_and_completeness(self):
        root = previous.OUT
        body = root / "run.json"
        summary = root / "run-metrics.json"
        saved, public = body.read_bytes(), summary.read_bytes()
        for field, changes in (
                ("metrics", dict(pin=self.pin)), ("metrics", dict(prior_s=0)),
                ("metrics", dict(quick_s=0)), ("metrics", dict(status="failed")),
                ("metrics", dict(cached_replay=False)), ("metrics", dict(streamed_layers=63)),
                ("metrics", dict(whole=dict(rows={}))), ("private", dict(receipt180="changed")),
                ("private", dict(receipt179="changed")), ("private", dict(source_manifest=""))):
            with self.subTest(field=field, keys=list(changes)):
                data = guard.load_state(root)
                data[field].update(changes)
                digest = sha256(prior._encode(data)).hexdigest()
                body.write_bytes(prior._encode(dict(data=data, sha256=digest)))
                summary.write_bytes(prior._encode(data["metrics"]))
                with self.assertRaises(ValueError):
                    self.job()
                self.assertFalse(guard.OUT.exists())
                body.write_bytes(saved)
                summary.write_bytes(public)
        summary.write_bytes(public + b" ")
        with self.assertRaises(ValueError):
            self.job()

    def test_hidden_gpu_required_throughout(self):
        for setting in ("0", None):
            with patch.dict(os.environ):
                if setting is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES")
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = setting
                with self.assertRaises(RuntimeError):
                    guard.preflight(self.pin, guard.OUT)
                with self.assertRaises(RuntimeError):
                    self.job()
                self.assertFalse(guard.OUT.exists())
        j = self.job()
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"), self.assertRaises(RuntimeError):
            j.save("checked")
        j.save("failed")
        self.assertEqual(guard.load_state(guard.OUT)["metrics"]["status"], "failed")

    def test_clock_and_limits(self):
        with patch.object(guard.time, "monotonic", return_value=100.) as clock:
            j = self.job()
            self.assertEqual(guard.remaining(j), 1800.)
            j.m["time_limit_s"] = 1750
            self.assertEqual(guard.remaining(j), 1750.)
            with patch.object(guard, "LIMIT_S", 1155):
                self.assertEqual(guard.remaining(j), 10.)
                clock.return_value += 10.
                with self.assertRaises(TimeoutError):
                    j.check()
            clock.return_value += 1740.
            with self.assertRaises(TimeoutError):
                j.save("checked")
            j.save("time_stop")
            j.close()
            self.assertEqual(guard.load_state(guard.OUT)["metrics"]["status"], "time_stop")
            with self.assertRaises(FileExistsError):
                self.job()

    def test_disk_and_host(self):
        j = self.job()
        used = sum(source.reserve(p) for p in (*guard.ANCESTORS, guard.OUT))
        with patch.object(source, "LIMIT", used+20):
            self.assertEqual(guard.reserve(guard.OUT, 20), used)
            with self.assertRaises(ValueError):
                guard.reserve(guard.OUT, 21)
            with self.assertRaises(ValueError):
                j.save()
        with patch.object(prior, "HOST", 1), self.assertRaises(MemoryError):
            j.check()

    def test_paths_and_locks(self):
        for p in (guard.SOURCE / "run.json", Path("runs/178-fold")):
            p.touch()
            with self.assertRaises(ValueError):
                self.job()
            p.unlink()
        guard.OUT.symlink_to(previous.OUT.resolve(), target_is_directory=True)
        with self.assertRaises(ValueError):
            self.job()
        guard.OUT.unlink()
        with self.assertRaises(ValueError):
            guard.Job(previous.OUT, self.pin)
        j = self.job()
        for path in (*guard.ANCESTORS, guard.OUT):
            fd = os.open(path, os.O_DIRECTORY)
            try:
                with self.assertRaises(BlockingIOError):
                    mode = fcntl.LOCK_SH if path == guard.SOURCE else fcntl.LOCK_EX
                    fcntl.flock(fd, mode | fcntl.LOCK_NB)
            finally:
                os.close(fd)
        j.save("inconclusive")
        self.assertEqual(guard.load_state(guard.OUT)["metrics"]["status"], "inconclusive")

    def test_preflight_offline_pin_and_allowlist(self):
        with patch.dict(os.environ, TRANSFORMERS_CACHE="wrong"), \
                patch.object(prior, "preflight") as parent, \
                patch.object(guard.subprocess, "check_output", return_value=b"") as git:
            guard.preflight(self.pin, guard.OUT)
            parent.assert_called_once_with(self.pin, guard.SOURCE)
            for i in range(177, 183):
                self.assertIn(Path(f"binary/world/qwen{i}/__init__.py"), git.call_args.args[0])
            self.assertNotIn("TRANSFORMERS_CACHE", os.environ)
            self.assertEqual(Path(os.environ["HF_HOME"]).parent, guard.OUT.resolve())
            self.assertEqual(Path(os.environ["TMPDIR"]), guard.OUT.resolve())
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            git.return_value = b"extra.py"
            with self.assertRaises(RuntimeError):
                guard.preflight(self.pin, guard.OUT)
