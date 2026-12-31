"""A fresh quick check, one owner-gated start, then intentional pauses only."""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

from ..qwen177 import guard as prior, source
from ..qwen178 import guard as old

SOURCE, SOURCE_PIN = old.SOURCE, old.SOURCE_PIN
OUT = Path("runs/179-fold")
QUICK_S, LIMIT_S = 20 * 60, prior.LIMIT["run"]
Pause, versions = prior.Pause, prior.versions
GIB, GPU, HOST = prior.GIB, prior.GPU, prior.HOST
RESIDENT, EXPORT = prior.RESIDENT, prior.EXPORT


def _paths(root):
    if (Path(root) != OUT or SOURCE.parent != OUT.parent or SOURCE == OUT
            or any(p.resolve() != Path.cwd() / p for p in (SOURCE, OUT))
            or os.path.lexists(OUT.parent / old.OUT.name)):
        raise ValueError("unexpected job directory or cancelled 178 output")


def preflight(pin, out):
    _paths(out)
    # Verifies exact HEAD, repository root, tracked cleanliness and 177.
    prior.preflight(pin, SOURCE)
    packages = [Path("binary/world") / f"qwen{i}" for i in (177, 178, 179)]
    if subprocess.check_output(["git", "ls-files", "-o", "--exclude-standard", "--", *packages]):
        raise RuntimeError("unexpected untracked code")
    # Also catch ignored Python additions and packages absent at this pin.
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
    """Include staged files from both phases and the retained download."""
    _paths(root)
    used = source.reserve(SOURCE) + source.reserve(root, extra_bytes)
    if used + extra_bytes > source.LIMIT:
        raise ValueError("combined 177 and 179 disk limit")
    return used


def _parent():
    """Check the receipt. source.Source rehashes every file at each stage."""
    source.reserve(SOURCE)
    m = prior.load_state(SOURCE, "download")["metrics"]
    expected = dict(pin=SOURCE_PIN, revision=source.REVISION, task="download",
                    status="complete", license_check=True, shards=len(source.SHARDS),
                    tensor_bytes=source.TENSOR_BYTES)
    if any(m.get(k) != v for k, v in expected.items()) or (SOURCE / "run.json").exists():
        raise ValueError("expected the completed download and no prior offline job")
    manifest = (SOURCE / "source" / "manifest.json").read_bytes()
    source._manifest(json.loads(manifest))
    return sha256(manifest).hexdigest()


def load_state(root):
    state = prior.load_state(Path(root), "run")
    if (Path(root) / "run-metrics.json").read_bytes() != prior._encode(state["metrics"]):
        raise ValueError("unfinished checkpoint")
    return state


class Job(old.Job):
    """The check and subsequent authorized run share one cumulative clock."""

    def __init__(self, root, pin, resume=False, quick=False):
        _paths(root)
        if resume and quick:
            raise ValueError("no quick check continuation")
        self.root, self.task, self.quick = Path(root), "run", quick
        self.start = self.last = time.monotonic()
        self.pause, self.gpu, self.fd = False, None, None
        self.finished = False
        self.source_fd = os.open(SOURCE, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            # Hold an exclusive lock on the directory without modifying it.
            fcntl.flock(self.source_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = _parent()
            identity = dict(pin=pin, revision=source.REVISION, packages=versions(),
                            task="fold179", source_pin=SOURCE_PIN)
            if quick:
                self.root.mkdir(mode=0o700)
            self.fd = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            reserve(self.root)
            if quick:
                self.m = dict(identity, elapsed_s=0., stage="preflight", stage_s={}, peak_rss=0)
                self.private = dict(source_manifest=manifest)
            else:
                state = load_state(self.root)
                self.m, self.private = state["metrics"], state["private"]
                expected = "paused" if resume else "checked"
                if (self.m["status"] != expected or self.private["source_manifest"] != manifest
                        or any(self.m.get(k) != v for k, v in identity.items())):
                    raise ValueError(f"expected identical {expected} job")
                elapsed, checked = self.m["elapsed_s"], self.m["quick_s"]
                if (not 0 <= checked < QUICK_S or not checked <= elapsed < LIMIT_S
                        or (not resume and checked != elapsed)):
                    raise ValueError("invalid or exhausted time budget")
                self.m["stage"] = "preflight"
            self.before = self.m["elapsed_s"]
            self.save()
        except BaseException:
            self.close()
            raise

    def check(self):
        super().check()
        if self.quick and self.m["elapsed_s"] >= QUICK_S:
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
