"""Offline checks including the successful 179 handoff and shared clock."""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import guard
from ..qwen177 import guard as prior, source
from ..qwen179 import guard as previous


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.parent = self.tmp / "177-qwen"
        self.previous = self.tmp / "179-fold"
        self.out = self.tmp / "180-fold"
        self.parent.mkdir()
        self.enterContext(patch.multiple(guard, SOURCE=self.parent, PREVIOUS=self.previous, OUT=self.out))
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
        # Create the previous receipt through 179 itself with a fixed clock.
        with patch.multiple(previous, SOURCE=self.parent, OUT=self.previous, versions=lambda: {}), \
                patch.object(previous.time, "monotonic", return_value=100.) as clock:
            done = previous.Job(self.previous, guard.PREVIOUS_PIN, quick=True)
            try:
                done.m["quick"] = dict(replay_exact=True, trials=[{} for _ in range(12)])
                clock.return_value += 177.
                done.save("checked")
            finally:
                done.close()

    def job(self, resume=False, quick=False):
        job = guard.Job(self.out, self.pin, resume=resume, quick=quick)
        self.addCleanup(job.close)
        return job

    def snapshot(self):
        return {k: k.read_bytes() for k in self.tmp.rglob("*") if k.is_file()}

    def checked(self):
        j = self.job(quick=True)
        j.save("checked")
        j.close()

    def test_one_quick_then_full_then_only_intentional_pause(self):
        src = self.snapshot()
        with self.assertRaises(FileNotFoundError):
            self.job()
        with self.assertRaises(FileNotFoundError):
            self.job(resume=True)
        with self.assertRaises(ValueError):
            self.job(quick=True, resume=True)
        self.assertFalse(self.out.exists())
        quick = self.job(quick=True)
        with self.assertRaises(ValueError):
            quick.save("complete")
        quick.pause = True
        quick.save(boundary=True)
        self.assertEqual(guard.load_state(self.out)["metrics"]["status"], "running")
        quick.save("checked")
        with self.assertRaises(ValueError):
            quick.save()
        quick.close()
        with self.assertRaises(ValueError):
            self.job(resume=True)
        with self.assertRaises(FileExistsError):
            self.job(quick=True)
        job = self.job()
        self.assertEqual(job.before, quick.m["elapsed_s"])
        self.assertEqual(job.m["status"], "running")
        self.assertEqual(job.m["task"], "fold180")
        self.assertEqual(job.m["prior_s"], 177.)
        with self.assertRaises(ValueError):
            job.save("checked")
        job.private["tape"] = [7, 2]
        job.pause = True
        job.save()
        self.assertEqual(guard.load_state(self.out)["metrics"]["status"], "running")
        with self.assertRaises(guard.Pause):
            job.save(boundary=True)
        job.close()
        with self.assertRaises(ValueError):
            self.job()
        resumed = self.job(resume=True)
        self.assertEqual(resumed.before, job.m["elapsed_s"])
        self.assertEqual(resumed.private["tape"], [7, 2])
        resumed.stage("test")
        resumed.save("complete")
        resumed.close()
        public = json.loads((self.out / "run-metrics.json").read_bytes())
        self.assertEqual(public["status"], "complete")
        self.assertFalse({"source_manifest", "prior_receipt", "tape"} & public.keys())
        self.assertGreaterEqual(public["elapsed_s"], resumed.before)
        self.assertEqual({k: k.read_bytes() for k in src}, src)
        for resume in (False, True):
            with self.assertRaises(ValueError):
                self.job(resume=resume)

    def test_identity_manifest_and_unchanged_source(self):
        self.checked()
        before = self.snapshot()
        with self.assertRaises(ValueError):
            guard.Job(self.out, "e"*40)
        self.versions.return_value = {"numpy": "other"}
        with self.assertRaises(ValueError):
            self.job()
        self.versions.return_value = {}
        self.manifest.write_bytes(before[self.manifest].replace(b"1"*64, b"2"*64))
        with self.assertRaises(ValueError):
            self.job()
        self.manifest.write_bytes(before[self.manifest])
        self.assertEqual(self.snapshot(), before)
        for name in ("run.json", "run-metrics.json"):
            f = self.out / name
            f.write_bytes(before[f].replace(b"checked", b"changed"))
            with self.assertRaises(ValueError):
                self.job()
            f.write_bytes(before[f])
        self.job()

    def rewrite_previous(self, **changes):
        state = guard.load_state(self.previous)
        state["metrics"].update(changes)
        body = dict(data=state, sha256=sha256(prior._encode(state)).hexdigest())
        (self.previous / "run.json").write_bytes(prior._encode(body))
        (self.previous / "run-metrics.json").write_bytes(prior._encode(state["metrics"]))

    def test_previous_receipt_cannot_be_changed_between_phases(self):
        self.checked()
        before = self.snapshot()
        self.rewrite_previous(disk_bytes=1234)
        with self.assertRaises(ValueError):
            self.job()
        for file in self.out.rglob("*"):
            if file.is_file():
                self.assertEqual(file.read_bytes(), before[file])

    def test_previous_pin_phase_replay_clock_and_completeness(self):
        valid = self.snapshot()
        for change in (dict(status="paused"), dict(status="running"), dict(status="complete"),
                       dict(status="failed"), dict(pin="a"*40), dict(task="fold180"),
                       dict(revision="b"*40), dict(source_pin="c"*40), dict(elapsed_s=178.),
                       dict(elapsed_s=0., quick_s=0.),
                       dict(elapsed_s=previous.QUICK_S, quick_s=previous.QUICK_S),
                       dict(quick=dict(replay_exact=False, trials=[{}]*12)),
                       dict(quick=dict(replay_exact=True, trials=[{}]*11))):
            with self.subTest(change=change):
                self.rewrite_previous(**change)
                with self.assertRaises(ValueError):
                    self.job(quick=True)
                self.assertFalse(self.out.exists())
                for file, contents in valid.items():
                    if file.parent == self.previous:
                        file.write_bytes(contents)
        (self.previous / "run-metrics.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.job(quick=True)
        self.assertFalse(self.out.exists())

    def test_previous_directory_link_rejected(self):
        new = self.tmp / "other"
        self.previous.rename(new)
        self.previous.symlink_to(new, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.job(quick=True)
        self.assertFalse(self.out.exists())

    def test_previous_locked_both_ways(self):
        fd = os.open(self.previous, os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                self.job(quick=True)
            self.assertFalse(self.out.exists())
            fcntl.flock(fd, fcntl.LOCK_UN)
            self.job(quick=True)
            with self.assertRaises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)

    def test_no_wrong_parent_or_old_run(self):
        with patch.object(guard, "SOURCE_PIN", "0"*40), self.assertRaises(ValueError):
            self.job(quick=True)
        run = self.parent / "run.json"
        run.touch()
        with self.assertRaises(ValueError):
            self.job(quick=True)
        run.unlink()
        old = self.tmp / "178-fold"
        old.symlink_to(self.out)
        with self.assertRaises(ValueError):
            self.job(quick=True)
        old.unlink()
        old.mkdir()
        with self.assertRaises(ValueError):
            self.job(quick=True)
        self.assertFalse(self.out.exists())

    def test_one_writer_and_no_retry_of_unfinished_check(self):
        job = self.job(quick=True)
        fd = os.open(self.parent, os.O_DIRECTORY)
        try:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        finally:
            os.close(fd)
        with self.assertRaises(BlockingIOError):
            self.job()
        job.close()
        before = self.snapshot()
        for options in (dict(quick=True), dict(resume=True), {}):
            with self.assertRaises((ValueError, FileExistsError)):
                self.job(**options)
        self.assertEqual(before, self.snapshot())

    def test_failed_quick_cannot_open_full(self):
        job = self.job(quick=True)
        job.save("failed")
        job.close()
        with self.assertRaises(ValueError):
            self.job()
        with self.assertRaises(ValueError):
            self.job(resume=True)

    def test_failed_full_cannot_restart(self):
        self.checked()
        job = self.job()
        job.save("failed")
        job.close()
        with self.assertRaises(ValueError):
            self.job()
        with self.assertRaises(ValueError):
            self.job(resume=True)

    def test_quick_cap(self):
        with patch.object(guard.time, "monotonic", return_value=100.) as clock:
            j = self.job(quick=True)
            clock.return_value += guard.QUICK_S
            with self.assertRaises(TimeoutError):
                j.save("checked")
            j.save("time_stop")
            j.close()
            with self.assertRaises(ValueError):
                self.job()

    def test_combined_clock_excludes_wait_and_expires(self):
        with patch.object(guard.time, "monotonic", return_value=100.) as clock:
            j = self.job(quick=True)
            clock.return_value += 60.
            j.save("checked")
            j.close()
            clock.return_value += 99_999.
            full = self.job()
            self.assertEqual(full.before, 60.)
            self.assertEqual(guard.remaining(full), guard.LIMIT_S - 177. - 60.)
            clock.return_value += guard.LIMIT_S - 177. - 61.
            full.check()
            self.assertEqual(guard.remaining(full), 1.)
            clock.return_value += 1.
            with self.assertRaises(TimeoutError):
                full.save("complete")
            full.save("time_stop")
            full.close()
            with self.assertRaises(ValueError):
                self.job(resume=True)

    def test_combined_disk_and_memory_limits(self):
        j = self.job(quick=True)
        (self.out / "cache").write_bytes(b"x"*4096)
        used = source.reserve(self.parent) + source.reserve(self.previous) + source.reserve(self.out)
        with patch.object(source, "LIMIT", used + 5):
            self.assertEqual(guard.reserve(self.out, 5), used)
            with self.assertRaises(ValueError):
                guard.reserve(self.out, 6)
            with self.assertRaises(ValueError):
                j.save()
        with patch.object(prior, "HOST", 1), self.assertRaises(MemoryError):
            j.check()

    def test_output_link_cannot_overwrite_parent(self):
        self.out.symlink_to(self.parent, target_is_directory=True)
        original = self.snapshot()
        with self.assertRaises(ValueError):
            self.job()
        self.assertEqual(self.snapshot(), original)

    def test_preflight_tracks_all_packages_and_keeps_caches_private(self):
        with patch.dict(os.environ, TRANSFORMERS_CACHE=str(self.parent)), \
                patch.object(prior, "preflight") as old, \
                patch.object(guard.subprocess, "check_output", return_value=b"") as git:
            guard.preflight(self.pin, self.out)
            old.assert_called_once_with(self.pin, self.parent)
            tracked = git.call_args.args[0]
            self.assertIn("--error-unmatch", tracked)
            for n in (177, 178, 179, 180):
                self.assertIn(Path(f"binary/world/qwen{n}/__init__.py"), tracked)
            self.assertNotIn("TRANSFORMERS_CACHE", os.environ)
            self.assertEqual(Path(os.environ["TMPDIR"]), self.out)
            self.assertEqual(Path(os.environ["HF_HOME"]).parent, self.out)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            git.return_value = b"extra.py"
            with self.assertRaises(RuntimeError):
                guard.preflight(self.pin, self.out)
