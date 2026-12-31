"""One CPU-only scan of the read-only 177 source, with prior receipts locked."""
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from ..qwen177 import guard as prior, source
from ..qwen177.structure import Plan
from ..qwen181 import guard as previous
from ..qwen181.quick import verify as verify181
from ..qwen181.shared import RANK, payload

SOURCE, SOURCE_PIN = previous.SOURCE, previous.SOURCE_PIN
PIN181 = "563d918ec35df5f5bac0de77187316c1af714620"
ANCESTORS = (SOURCE, previous.CHECK179, previous.CHECK180, previous.OUT)
OUT = Path("runs/182-scan")
QUICK_S, LIMIT_S = 30 * 60, previous.LIMIT_S
GIB, HOST, RESIDENT = prior.GIB, prior.HOST, prior.RESIDENT
versions, load_state = prior.versions, previous.load_state


def _cpu_only():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("182 requires CUDA_VISIBLE_DEVICES empty")


def _paths(root):
    previous._paths(previous.OUT)  # Includes the absence of the cancelled 178.
    if (Path(root) != OUT or OUT.parent != SOURCE.parent or OUT in ANCESTORS
            or OUT.resolve() != Path.cwd() / OUT):
        raise ValueError("unexpected job directory")


def preflight(pin, out):
    _cpu_only()
    _paths(out)
    prior.preflight(pin, SOURCE)
    packages = [Path("binary/world") / f"qwen{i}" for i in range(177, 183)]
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
    _paths(root)
    used = sum(source.reserve(p) for p in ANCESTORS) + source.reserve(root, extra_bytes)
    if used + extra_bytes > source.LIMIT:
        raise ValueError("combined 177, 179, 180, 181 and 182 disk limit")
    return used


def _history():
    """Validate the full chain before creating the new job directory."""
    prior_s, chain = previous._history()
    source.reserve(previous.OUT)
    state = load_state(previous.OUT)
    m, private = state["metrics"], state["private"]
    expected = dict(pin=PIN181, revision=source.REVISION, task="shared181",
                    status="checked", source_pin=SOURCE_PIN, previous_pin=previous.PIN180,
                    prior_s=prior_s, rank=RANK, discovery_rows=2048, scored_sites=256,
                    streamed_factor_bytes_per_arm=payload()[1])
    elapsed = m.get("elapsed_s")
    if (any(m.get(k) != v for k, v in expected.items())
            or any(private.get(k) != v for k, v in chain.items())
            or type(elapsed) not in (int, float) or not 0 < elapsed < previous.QUICK_S
            or m.get("quick_s") != elapsed or m.get("gpu_parity") is not True):
        raise ValueError("expected checked-only 181 linked to 180, 179 and 177")
    verify181(SimpleNamespace(m=m.copy(), private=private), Plan(source.CONFIG), 256, RANK)
    return prior_s + elapsed, dict(chain, receipt181=sha256(prior._encode(state)).hexdigest())


def remaining(job):
    cap = min(QUICK_S, job.m.get("time_limit_s", QUICK_S), LIMIT_S - job.m["prior_s"])
    return cap - job.m["elapsed_s"]


class Job:
    """No GPU path, full phase, pause, overwrite or continuation."""

    stage = prior.Job.stage

    def __init__(self, root, pin):
        _cpu_only()
        _paths(root)
        self.root, self.task = Path(root), "run"
        self.start = self.last = time.monotonic()
        self.before, self.gpu, self.fd = 0., None, None
        self.finished = False
        self._locks = []
        try:
            for path in ANCESTORS:
                fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
                self._locks.append(fd)
                mode = fcntl.LOCK_EX if path == SOURCE else fcntl.LOCK_SH
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
            prior_s, self.private = _history()
            self.m = dict(pin=pin, revision=source.REVISION, task="scan182", packages=versions(),
                          source_pin=SOURCE_PIN, previous_pin=PIN181, prior_s=prior_s,
                          elapsed_s=0., stage="preflight", stage_s={}, peak_rss=0)
            self.root.mkdir(mode=0o700)
            self.fd = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.save()
        except BaseException:
            self.close()
            raise

    def close(self):
        prior.Job.close(self)
        while self._locks:
            os.close(self._locks.pop())

    def check(self):
        _cpu_only()
        prior.Job.check(self)
        if remaining(self) <= 0:
            raise TimeoutError

    def save(self, status="running"):
        if self.fd is None or self.finished:
            raise ValueError("closed or finished check")
        if status in ("running", "checked", "inconclusive"):
            self.check()
        elif status in ("failed", "time_stop"):
            self.m["elapsed_s"] = time.monotonic() - self.start
        else:
            raise ValueError("invalid status for a quick check")
        if status == "checked":
            self.m["quick_s"] = self.m["elapsed_s"]
        self.m.update(status=status, disk_bytes=reserve(self.root))
        data = dict(metrics=self.m, private=self.private)
        body = prior._encode(dict(data=data, sha256=sha256(prior._encode(data)).hexdigest()))
        summary = prior._encode(self.m)
        reserve(self.root, len(body) + len(summary))
        prior._write(self.root, "run.json", body)
        prior._write(self.root, "run-metrics.json", summary)
        self.finished = status != "running"
