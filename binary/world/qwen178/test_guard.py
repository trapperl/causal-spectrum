"""Temporary synthetic download receipts only. Never connect to the Hub."""
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import guard
from ..qwen177 import guard as prior, source


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.parent = self.tmp / "177-qwen"
        self.out = self.tmp / "178-fold"
        self.parent.mkdir()
        self.enterContext(patch.multiple(guard, SOURCE=self.parent, OUT=self.out))
        self.versions = self.enterContext(patch.object(guard, "versions", return_value={}))
        done = prior.Job(self.parent, "download", guard.SOURCE_PIN, {})
        try:
            done.m.update(license_check=True, shards=17, tensor_bytes=source.TENSOR_BYTES)
            done.save("complete")
        finally:
            done.close()
        path = self.parent / "source"
        path.mkdir()
        self.manifest = path / "manifest.json"
        files = {k: [1, "0"*40] for k in source.FILES}
        for name in source.SHARDS:
            files[name] = [source.TENSOR_BYTES//17 + 1, "1"*64]
        self.manifest.write_text(json.dumps(dict(files=files, revision=source.REVISION,
                                                 model=source.MODEL)))
        self.pin = "d"*40

    def job(self, resume=False):
        job = guard.Job(self.out, self.pin, resume=resume)
        self.addCleanup(job.close)
        return job

    def snapshot(self):
        return {k: k.read_bytes() for k in self.parent.rglob("*") if k.is_file()}

    def pause(self):
        j = self.job()
        j.private["tape"] = [7, 2]
        j.pause = True
        j.save()
        self.assertEqual(guard.load_state(self.out)["metrics"]["status"], "running")
        with self.assertRaises(guard.Pause):
            j.save(boundary=True)
        j.close()
        return j.m["elapsed_s"]

    def test_pause_and_private_receipt(self):
        original = self.snapshot()
        elapsed = self.pause()
        with self.assertRaises(ValueError):
            guard.Job(self.out, "e"*40, True)
        self.versions.return_value = {"numpy": "other"}
        with self.assertRaises(ValueError):
            self.job(True)
        self.versions.return_value = {}
        resumed = self.job(True)
        self.assertEqual(resumed.before, elapsed)
        self.assertEqual(resumed.private["tape"], [7, 2])
        resumed.stage("test")
        resumed.save("complete")
        resumed.close()
        public = json.loads((self.out / "run-metrics.json").read_bytes())
        self.assertEqual(public["status"], "complete")
        self.assertNotIn("source_manifest", public)
        self.assertNotIn("tape", public)
        self.assertGreaterEqual(public["elapsed_s"], elapsed)
        self.assertEqual(self.snapshot(), original)
        with self.assertRaises(ValueError):
            self.job(True)

    def test_mutated_source_and_job_digests(self):
        self.pause()
        original = self.manifest.read_bytes()
        self.manifest.write_bytes(original.replace(b"1"*64, b"2"*64))
        with self.assertRaises(ValueError):
            self.job(True)
        self.manifest.write_bytes(original)
        checkpoint = self.out / "run.json"
        checkpoint.write_bytes(checkpoint.read_bytes().replace(b"[7,2]", b"[5,2]"))
        with self.assertRaises(ValueError):
            self.job(True)

    def test_no_use_of_mismatched_or_launched_parent(self):
        with patch.object(guard, "SOURCE_PIN", "0"*40), self.assertRaises(ValueError):
            self.job()
        (self.parent / "run.json").touch()
        with self.assertRaises(ValueError):
            self.job()
        self.assertFalse(self.out.exists())

    def test_one_writer_and_no_retry(self):
        job = self.job()
        fd = os.open(self.parent, os.O_DIRECTORY)
        try:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
        with self.assertRaises(BlockingIOError):
            self.job(True)
        with self.assertRaises(FileExistsError):
            self.job()
        job.close()
        with self.assertRaises(ValueError):
            self.job(True)

    def test_shared_budget_accounts_for_staging(self):
        j = self.job()
        (self.out / "cache").write_bytes(b"x"*4096)
        used = source.reserve(self.parent) + source.reserve(self.out)
        with patch.object(source, "LIMIT", used + 5):
            self.assertEqual(guard.reserve(self.out, 5), used)
            with self.assertRaises(ValueError):
                guard.reserve(self.out, 6)
            with self.assertRaises(ValueError):
                j.save()
        with patch.dict(prior.LIMIT, run=0), self.assertRaises(TimeoutError):
            j.check()
        with patch.object(prior, "HOST", 1), self.assertRaises(MemoryError):
            j.check()

    def test_output_link_cannot_overwrite_parent(self):
        self.out.symlink_to(self.parent, target_is_directory=True)
        original = self.snapshot()
        with self.assertRaises(ValueError):
            self.job(True)
        self.assertEqual(self.snapshot(), original)

    def test_preflight_keeps_caches_away_from_source(self):
        with patch.dict(os.environ, TRANSFORMERS_CACHE=str(self.parent)), \
                patch.object(prior, "preflight") as old, \
                patch.object(guard.subprocess, "check_output", return_value=b"") as git:
            guard.preflight(self.pin, self.out)
            old.assert_called_once_with(self.pin, self.parent)
            self.assertNotIn("TRANSFORMERS_CACHE", os.environ)
            self.assertEqual(Path(os.environ["TMPDIR"]), self.out)
            self.assertEqual(Path(os.environ["HF_HOME"]).parent, self.out)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            git.return_value = b"extra.py"
            with self.assertRaises(RuntimeError):
                guard.preflight(self.pin, self.out)
