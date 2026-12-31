"""Single offline 181 check. Share the clock, disk and immutable source with 179–180."""
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import time

from ..qwen177 import guard as prior, source
from ..qwen180 import guard as previous
from ..qwen180.quick import verify as verify180

SOURCE, SOURCE_PIN = previous.SOURCE, previous.SOURCE_PIN
CHECK179, CHECK180 = previous.PREVIOUS, previous.OUT
PIN180 = "72b70f28420c1ca5767f946cf694cac514da2c97"
OUT = Path("runs/181-shared")
QUICK_S, LIMIT_S = 30 * 60, previous.LIMIT_S
GIB, HOST, GPU, RESIDENT = prior.GIB, prior.HOST, prior.GPU, prior.RESIDENT
versions, load_state = prior.versions, previous.load_state


def _paths(root):
    previous._paths(CHECK180)  # Includes source, 179, 180 and absence of 178.
    if (Path(root) != OUT or OUT.parent != SOURCE.parent or OUT in (SOURCE, CHECK179, CHECK180)
            or OUT.resolve() != Path.cwd() / OUT):
        raise ValueError("unexpected job directory")


def preflight(pin, out):
    _paths(out)
    prior.preflight(pin, SOURCE)
    packages = [Path("binary/world") / f"qwen{i}" for i in range(177, 182)]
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
    used = sum(source.reserve(p) for p in (SOURCE, CHECK179, CHECK180))
    used += source.reserve(root, extra_bytes)
    if used + extra_bytes > source.LIMIT:
        raise ValueError("combined 177, 179, 180 and 181 disk limit")
    return used


def _history():
    """Verify the earlier receipt chain. Source() rehashes the actual shards."""
    manifest = previous._parent()
    time179, receipt179 = previous._checked(manifest)
    source.reserve(CHECK180)
    state = load_state(CHECK180)
    m, private = state["metrics"], state["private"]
    expected = dict(pin=PIN180, revision=source.REVISION, task="fold180",
                    status="checked", source_pin=SOURCE_PIN,
                    previous_pin=previous.PREVIOUS_PIN, prior_s=time179)
    elapsed = m.get("elapsed_s")
    if (any(m.get(k) != v for k, v in expected.items())
            or private.get("source_manifest") != manifest
            or private.get("prior_receipt") != receipt179
            or type(elapsed) not in (int, float) or not 0 < elapsed < previous.QUICK_S
            or m.get("quick_s") != elapsed or m.get("quick", {}).get("replay_exact") is not True):
        raise ValueError("expected checked-only 180 linked to 179 and 177")
    verify180(m["quick"], source.CONFIG)
    return time179 + elapsed, dict(source_manifest=manifest, receipt179=receipt179,
                                   receipt180=sha256(prior._encode(state)).hexdigest())


def remaining(job):
    return min(QUICK_S, LIMIT_S - job.m["prior_s"]) - job.m["elapsed_s"]


class Job(prior.Job):
    """Only a fresh quick check. No full phase, pause or continuation."""

    def __init__(self, root, pin):
        _paths(root)
        self.root, self.task = Path(root), "run"
        self.start = self.last = time.monotonic()
        self.before, self.gpu, self.fd = 0., None, None
        self.finished = False
        self._locks = []
        try:
            for path in (SOURCE, CHECK179, CHECK180):
                fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
                self._locks.append(fd)
                mode = fcntl.LOCK_EX if path == SOURCE else fcntl.LOCK_SH
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
            prior_s, self.private = _history()
            self.m = dict(pin=pin, revision=source.REVISION, task="shared181", packages=versions(),
                          source_pin=SOURCE_PIN, previous_pin=PIN180, prior_s=prior_s,
                          elapsed_s=0., stage="preflight", stage_s={}, peak_rss=0)
            self.root.mkdir(mode=0o700)
            self.fd = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.save()
        except BaseException:
            self.close()
            raise

    def close(self):
        super().close()
        while self._locks:
            os.close(self._locks.pop())

    def check(self):
        super().check()
        if self.gpu is not None:
            free, _ = self.gpu.mem_get_info()
            self.m["peak_free_drop"] = max(self.m.get("peak_free_drop", 0),
                                            self.m["start_free"] - free)
            if self.m["peak_free_drop"] > 20 * GIB:
                raise MemoryError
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
