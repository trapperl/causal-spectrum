"""Local Linux runner. Keep every private cursor outside the public summary."""
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import time
from tempfile import NamedTemporaryFile

from . import source

GIB = 1 << 30
GPU = 18 * GIB                  # allocator. Preserve driver/display headroom
RESIDENT = 17 * GIB            # one GiB for activations and scoring
EXPORT = 22_000_000_000        # preserve a portable compact copy if this small
HOST = 16 * GIB
LIMIT = {"download": 4*3600, "run": 6*3600}
OUT = Path("runs/177-qwen")
EXPECTED = dict(torch="2.16.0", numpy="2.3.5", transformers="4.57.3",
                safetensors="0.7.0", huggingface_hub="0.36.0", accelerate="1.12.0")


def versions():
    found = {k: version(k) for k in EXPECTED}
    if sys.version_info[:2] != (3, 12) or any(
            found[k].split("+")[0] != v for k, v in EXPECTED.items()):
        raise RuntimeError("unexpected environment")
    return dict(found, python=sys.version.split()[0])


def preflight(pin, out):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()
    if (not re.fullmatch("[a-f0-9]{40}", pin) or git("rev-parse", "HEAD") != pin
            or Path(git("rev-parse", "--show-toplevel")).resolve() != Path.cwd()
            or git("status", "--porcelain", "--untracked-files=no")
            or git("ls-files", "-o", "--exclude-standard", "binary/world/qwen177")
            or Path(out) != OUT or OUT.resolve() != Path.cwd() / OUT):
        raise RuntimeError("wrong pin, checkout or job directory")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _write(root, name, body):
    if len(body) > 4 << 20:
        raise ValueError("oversize checkpoint")
    source.reserve(root, len(body))
    path = root / name
    with NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    fd = os.open(root, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if path.read_bytes() != body:
        raise RuntimeError("checkpoint readback")


def load_state(root, task):
    obj = json.loads((root / (task + ".json")).read_bytes())
    if obj["sha256"] != sha256(_encode(obj["data"])).hexdigest():
        raise ValueError("state digest")
    return obj["data"]


class Pause(Exception):
    pass


class Job:
    """One writer. Only SIGUSR1 at an explicit safe boundary permits continuation."""

    def __init__(self, root, task, pin, packages, resume=False):
        self.root, self.task = root, task
        self.start = self.last = time.monotonic()
        self.pause = False
        self.gpu = None
        self.fd = os.open(root, os.O_DIRECTORY)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            source.reserve(root)
            if task == "run":
                done = load_state(root, "download")["metrics"]
                if done["status"] != "complete" or done["pin"] != pin:
                    raise ValueError("unverified download")
            identity = dict(pin=pin, revision=source.REVISION, packages=packages, task=task)
            path = root / (task + ".json")
            if resume:
                state = load_state(root, task)
                m = state["metrics"]
                if (task != "run" or m["status"] != "paused"
                        or any(m.get(k) != v for k, v in identity.items())):
                    raise ValueError("only an identical intentional pause may resume")
                self.m, self.private = m, state["private"]
            else:
                if path.exists():
                    raise ValueError("job already started")
                self.m = dict(identity, elapsed_s=0., stage="preflight", stage_s={}, peak_rss=0)
                self.private = {}
            self.before = self.m["elapsed_s"]
            self.save()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def check(self):
        now = time.monotonic()
        m = self.m
        m["elapsed_s"] = self.before + now - self.start
        stage = m["stage"]
        m["stage_s"][stage] = m["stage_s"].get(stage, 0.) + now - self.last
        self.last = now
        m["peak_rss"] = max(m["peak_rss"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        if m["elapsed_s"] >= LIMIT[self.task]:
            raise TimeoutError
        if m["peak_rss"] > HOST:
            raise MemoryError
        if self.gpu is not None:
            cuda = self.gpu
            m["peak_reserved"] = max(cuda.max_memory_reserved(), m.get("peak_reserved", 0))
            m["peak_allocated"] = max(cuda.max_memory_allocated(), m.get("peak_allocated", 0))
            peaks = m.setdefault("gpu_by_stage", {}).setdefault(stage, {})
            for name, value in (("allocated", cuda.memory_allocated()), ("reserved", cuda.memory_reserved())):
                peaks[name] = max(peaks.get(name, 0), value)
            if m["peak_reserved"] > GPU:
                raise MemoryError

    def save(self, status="running", boundary=False):
        if status == "running":
            self.check()
        if boundary and self.pause:
            status = "paused"
        self.m.update(status=status, disk_bytes=source.reserve(self.root))
        data = dict(metrics=self.m, private=self.private)
        body = _encode(dict(data=data, sha256=sha256(_encode(data)).hexdigest()))
        _write(self.root, self.task + ".json", body)
        _write(self.root, self.task + "-metrics.json", _encode(self.m))
        if status == "paused":
            raise Pause

    def stage(self, name):
        self.check()
        self.m["stage"] = name
        self.save()

    def enable_pause(self):
        signal.signal(signal.SIGUSR1, lambda *_: setattr(self, "pause", True))

    def start_cuda(self):
        import torch
        cuda = torch.cuda
        if (cuda.device_count() != 1 or "4090" not in cuda.get_device_name()
                or not cuda.is_bf16_supported()):
            raise RuntimeError("wrong GPU")
        free, total = cuda.mem_get_info()
        self.m.update(start_free=free, total_gpu=total)
        if free < 20 * GIB:
            raise MemoryError
        cuda.set_per_process_memory_fraction(GPU / total)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        self.gpu = cuda
