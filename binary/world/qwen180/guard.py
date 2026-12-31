"""180 retains the 177 source and the checked-only 179 run, both read-only."""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

from ..qwen177 import guard as prior, source
from ..qwen178 import guard as old
from ..qwen179 import guard as previous

SOURCE, SOURCE_PIN = previous.SOURCE, previous.SOURCE_PIN
PREVIOUS = previous.OUT
PREVIOUS_PIN = "fdb517afa92c301ebbc635bb754b2b6c3e77a790"
OUT = Path("runs/180-fold")
QUICK_S, LIMIT_S = previous.QUICK_S, previous.LIMIT_S
Pause, versions = prior.Pause, prior.versions
GIB, GPU, HOST = prior.GIB, prior.GPU, prior.HOST
RESIDENT, EXPORT = prior.RESIDENT, prior.EXPORT
load_state = previous.load_state


def _paths(root):
    paths = (SOURCE, PREVIOUS, OUT)
    if (Path(root) != OUT or len(set(paths)) != 3
            or any(p.parent != OUT.parent or p.resolve() != Path.cwd() / p for p in paths)
            or os.path.lexists(OUT.parent / old.OUT.name)):
        raise ValueError("unexpected job directory or cancelled 178 output")


def preflight(pin, out):
    _paths(out)
    prior.preflight(pin, SOURCE)
    packages = [Path("binary/world") / f"qwen{i}" for i in range(177, 181)]
    if subprocess.check_output(["git", "ls-files", "-o", "--exclude-standard", "--", *packages]):
        raise RuntimeError("unexpected untracked code")
    files = sorted({p / "__init__.py" for p in packages}
                   | {f for p in packages for f in p.rglob("*.py")})
    subprocess.check_output(["git", "ls-files", "--error-unmatch", "--", *files])
    private = OUT.resolve()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HOME=str(private / "hf"), HF_HUB_CACHE=str(private / "hf" / "hub"),
                      TMPDIR=str(private))
    for key in ("TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE",
                "PYTORCH_PRETRAINED_BERT_CACHE", "HUGGINGFACE_HUB_CACHE"):
        os.environ.pop(key, None)


def reserve(root, extra_bytes=0):
    """Count every file including staged data, under one 100 GB limit."""
    _paths(root)
    used = source.reserve(SOURCE) + source.reserve(PREVIOUS) + source.reserve(root, extra_bytes)
    if used + extra_bytes > source.LIMIT:
        raise ValueError("combined 177, 179 and 180 disk limit")
    return used


def _parent():
    """Check the download receipt. source.Source separately rehashes each file."""
    source.reserve(SOURCE)
    m = prior.load_state(SOURCE, "download")["metrics"]
    expected = dict(pin=SOURCE_PIN, revision=source.REVISION, task="download",
                    status="complete", license_check=True, shards=len(source.SHARDS),
                    tensor_bytes=source.TENSOR_BYTES)
    if any(m.get(k) != v for k, v in expected.items()) or (SOURCE / "run.json").exists():
        raise ValueError("expected the completed download and no 177 offline job")
    manifest = (SOURCE / "source" / "manifest.json").read_bytes()
    source._manifest(json.loads(manifest))
    return sha256(manifest).hexdigest()


def _checked(manifest):
    """The previous quick phase must have stopped before the 179 full run."""
    source.reserve(PREVIOUS)
    state = load_state(PREVIOUS)
    m = state["metrics"]
    expected = dict(pin=PREVIOUS_PIN, revision=source.REVISION, task="fold179",
                    status="checked", source_pin=SOURCE_PIN)
    elapsed = m.get("elapsed_s")
    report = m.get("quick", {})
    if (any(m.get(k) != v for k, v in expected.items())
            or state["private"].get("source_manifest") != manifest
            or type(elapsed) not in (float, int) or not 0 < elapsed < previous.QUICK_S
            or m.get("quick_s") != elapsed or report.get("replay_exact") is not True
            or len(report.get("trials", [])) != 12):
        raise ValueError("expected checked-only 179 from the same download")
    return elapsed, sha256(prior._encode(state)).hexdigest()


def remaining(job):
    """Seconds left after the 179 check and all active phases of 180."""
    return LIMIT_S - job.m["prior_s"] - job.m["elapsed_s"]


class Job(old.Job):
    """One new check, one authorized full launch and intentional pauses only."""

    def __init__(self, root, pin, resume=False, quick=False):
        _paths(root)
        if resume and quick:
            raise ValueError("no quick check continuation")
        self.root, self.task, self.quick = Path(root), "run", quick
        self.start = self.last = time.monotonic()
        self.pause, self.gpu, self.fd = False, None, None
        self.finished = False
        self.previous_fd = None
        self.source_fd = os.open(SOURCE, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(self.source_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.previous_fd = os.open(PREVIOUS, os.O_DIRECTORY | os.O_NOFOLLOW)
            fcntl.flock(self.previous_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            manifest = _parent()
            prior_s, receipt = _checked(manifest)
            identity = dict(pin=pin, revision=source.REVISION, packages=versions(),
                            task="fold180", source_pin=SOURCE_PIN,
                            previous_pin=PREVIOUS_PIN, prior_s=prior_s)
            if quick:
                self.root.mkdir(mode=0o700)
            self.fd = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            reserve(self.root)
            if quick:
                self.m = dict(identity, elapsed_s=0., stage="preflight", stage_s={}, peak_rss=0)
                self.private = dict(source_manifest=manifest, prior_receipt=receipt)
            else:
                state = load_state(self.root)
                self.m, self.private = state["metrics"], state["private"]
                expected = "paused" if resume else "checked"
                if (self.m["status"] != expected or self.private["source_manifest"] != manifest
                        or self.private["prior_receipt"] != receipt
                        or any(self.m.get(k) != v for k, v in identity.items())):
                    raise ValueError(f"expected identical {expected} job")
                elapsed, checked = self.m["elapsed_s"], self.m["quick_s"]
                if (not 0 <= checked < QUICK_S or not checked <= elapsed < LIMIT_S - prior_s
                        or (not resume and checked != elapsed)):
                    raise ValueError("invalid or exhausted time budget")
                self.m["stage"] = "preflight"
            self.before = self.m["elapsed_s"]
            self.save()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.previous_fd is not None:
            os.close(self.previous_fd)
            self.previous_fd = None
        super().close()

    def check(self):
        super().check()
        if remaining(self) <= 0 or (self.quick and self.m["elapsed_s"] >= QUICK_S):
            raise TimeoutError

    def save(self, status="running", boundary=False):
        if self.fd is None or self.finished:
            raise ValueError("closed or finished job")
        if status == "running" or status == ("checked" if self.quick else "complete"):
            self.check()
        elif status in ("failed", "time_stop"):
            self.m["elapsed_s"] = self.before + time.monotonic() - self.start
        else:
            raise ValueError("invalid job status for this phase")
        if status == "checked":
            self.m["quick_s"] = self.m["elapsed_s"]
        if status == "running" and boundary and self.pause and not self.quick:
            status = "paused"
        self.m.update(status=status, disk_bytes=reserve(self.root))
        data = dict(metrics=self.m, private=self.private)
        body = prior._encode(dict(data=data, sha256=sha256(prior._encode(data)).hexdigest()))
        summary = prior._encode(self.m)
        reserve(self.root, len(body) + len(summary))
        prior._write(self.root, "run.json", body)
        prior._write(self.root, "run-metrics.json", summary)
        self.finished = status != "running"
        if status == "paused":
            raise Pause
