"""178 uses 177's completed download read-only. Both directories share one quota."""
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import time

from ..qwen177 import guard as prior, source

SOURCE = prior.OUT
SOURCE_PIN = "a1bbe3f97e9e99f278fecfb6b3d0b1f13862f589"
OUT = Path("runs/178-fold")
LIMIT_S = prior.LIMIT["run"]
Pause = prior.Pause
versions = prior.versions
GIB, GPU, HOST = prior.GIB, prior.GPU, prior.HOST
RESIDENT, EXPORT = prior.RESIDENT, prior.EXPORT


def _paths(root):
    if (Path(root) != OUT or SOURCE.parent != OUT.parent or SOURCE == OUT
            or any(p.resolve() != Path.cwd() / p for p in (SOURCE, OUT))):
        raise ValueError("unexpected job directory")


def preflight(pin, out):
    _paths(out)
    # The parent guard already checks HEAD, tracked changes and the 177 package.
    prior.preflight(pin, SOURCE)
    if subprocess.check_output(["git", "ls-files", "-o", "--exclude-standard",
                                "binary/world/qwen178"]):
        raise RuntimeError("untracked 178 code")
    private = OUT.resolve()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HOME=str(private / "hf"), HF_HUB_CACHE=str(private / "hf" / "hub"),
                      TMPDIR=str(private))
    # Do not inherit a tokenizer cache pointing into the previous job.
    for key in ("TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE",
                "PYTORCH_PRETRAINED_BERT_CACHE", "HUGGINGFACE_HUB_CACHE"):
        os.environ.pop(key, None)


def reserve(root, extra_bytes=0):
    """Count all staged data too. The two directories have the same parent."""
    _paths(root)
    used = source.reserve(SOURCE) + source.reserve(root, extra_bytes)
    if used + extra_bytes > source.LIMIT:
        raise ValueError("combined 177 and 178 disk limit")
    return used


def _parent():
    """Check the download receipt. source.Source separately rehashes every file."""
    source.reserve(SOURCE)
    m = prior.load_state(SOURCE, "download")["metrics"]
    expected = dict(pin=SOURCE_PIN, revision=source.REVISION, task="download",
                    status="complete", license_check=True, shards=len(source.SHARDS),
                    tensor_bytes=source.TENSOR_BYTES)
    if (any(m.get(k) != v for k, v in expected.items()) or (SOURCE / "run.json").exists()):
        raise ValueError("expected the completed download and no prior offline job")
    manifest = (SOURCE / "source" / "manifest.json").read_bytes()
    source._manifest(json.loads(manifest))
    return sha256(manifest).hexdigest()


def load_state(root):
    return prior.load_state(Path(root), "run")


class Job(prior.Job):
    """Reuse 177's CPU/GPU checks, CUDA cap, time accounting and pause handler."""

    def __init__(self, root, pin, resume=False):
        _paths(root)
        self.root, self.task = Path(root), "run"
        self.start = self.last = time.monotonic()
        self.pause, self.gpu, self.fd = False, None, None
        self.source_fd = os.open(SOURCE, os.O_DIRECTORY)
        try:
            fcntl.flock(self.source_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            manifest = _parent()
            identity = dict(pin=pin, revision=source.REVISION, packages=versions(),
                            task="fold178", source_pin=SOURCE_PIN)
            if not resume:
                self.root.mkdir(mode=0o700)
            self.fd = os.open(self.root, os.O_DIRECTORY)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            reserve(self.root)
            if resume:
                state = load_state(self.root)
                self.m, self.private = state["metrics"], state["private"]
                if (self.m["status"] != "paused" or self.private["source_manifest"] != manifest
                        or any(self.m.get(k) != v for k, v in identity.items())):
                    raise ValueError("only an identical intentional pause may resume")
            else:
                self.m = dict(identity, elapsed_s=0., stage="preflight", stage_s={}, peak_rss=0)
                self.private = dict(source_manifest=manifest)
            self.before = self.m["elapsed_s"]
            if not math.isfinite(self.before) or not 0 <= self.before < LIMIT_S:
                raise ValueError("invalid or exhausted time budget")
            self.save()
        except BaseException:
            self.close()
            raise

    def close(self):
        super().close()
        if self.source_fd is not None:
            os.close(self.source_fd)
            self.source_fd = None

    def save(self, status="running", boundary=False):
        if status in ("running", "complete"):
            self.check()
        elif status in ("failed", "time_stop"):
            self.m["elapsed_s"] = self.before + time.monotonic() - self.start
        else:
            raise ValueError("invalid job status")
        if status == "running" and boundary and self.pause:
            status = "paused"
        self.m.update(status=status, disk_bytes=reserve(self.root))
        data = dict(metrics=self.m, private=self.private)
        body = prior._encode(dict(data=data, sha256=sha256(prior._encode(data)).hexdigest()))
        summary = prior._encode(self.m)
        reserve(self.root, len(body) + len(summary))
        prior._write(self.root, "run.json", body)
        prior._write(self.root, "run-metrics.json", summary)
        if status == "paused":
            raise Pause
