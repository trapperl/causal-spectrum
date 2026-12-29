"""Offline, single-GPU distillation. Run from project root after staging inputs."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import signal
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
GIB = 1 << 30
HEADER = b"id\tstudent\tsurface\thuman\tno_walk\tv6\tnearest\n"


def ms():
    return time.monotonic_ns() // 1_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def size(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def options():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "model", "base", "train", "dev", "world", "eval"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seconds", type=int, default=32400)
    p.add_argument("--count", type=int, default=32768)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--smoke-rows", type=int, default=64)
    p.add_argument("--smoke-only", action="store_true")
    a = p.parse_args()
    require(0 < a.seconds <= 36000 and 1 <= a.batch <= 4, "invalid time or batch")
    require(0 < a.smoke_rows < a.count and a.smoke_rows % a.batch == 0,
            "smoke needs a proper prefix of whole batches")
    a.out = a.out.resolve()
    require((Path.cwd() / "runs") in a.out.parents, "choose a new directory under runs/")
    for f in [a.train, a.dev, a.base, a.world, a.eval, a.model]:
        path = f.resolve(strict=True)
        require(Path.cwd() in path.parents and a.out not in path.parents and
                path != a.out and path not in a.out.parents, "stage inputs separately inside project")
    require(a.model.is_dir(), "--model must be a local directory")
    a.world, a.eval = a.world.resolve(), a.eval.resolve()
    return a


def git_revision():
    try:
        return sp.check_output(["git", "rev-parse", "HEAD"], stderr=sp.DEVNULL,
                               text=True, timeout=5).strip()
    except (OSError, sp.SubprocessError):
        return "unknown"


def configuration(a):
    versions = {"python": sys.version.split()[0]}
    for name in ["transformers", "torch", "numpy", "safetensors", "accelerate", "tokenizers"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "absent"
    paths = {n: getattr(a, n) for n in ("base", "train", "dev", "world", "eval")}
    paths.update({p.name: p for p in HERE.glob("*.py")})
    # teacher.py also validates the actual model file hashes before resuming.
    manifest = sorted((str(f.relative_to(a.model)), f.stat().st_size, f.stat().st_mtime_ns)
                      for f in a.model.rglob("*") if f.is_file())
    return dict(commit=git_revision(), packages=versions, count=a.count, batch=a.batch,
                smoke_rows=a.smoke_rows, budget_s=a.seconds, inputs={k: digest(f) for k, f in paths.items()},
                model_manifest=hashlib.sha256(json.dumps(manifest).encode()).hexdigest())


def match(human, answers, output, sample, n):
    """Ensure all arms train on exactly the usable teacher decisions, in order."""
    yes = no = 0
    with human.open("rb") as gold, answers.open("rb") as labels, output.open("wb") as out, \
            sample.open("wb") as questions:
        for _ in range(n):
            row = gold.readline()
            h = row.rstrip(b"\n").split(b"\t")
            t = labels.readline().rstrip(b"\n").split(b"\t")
            require(len(h) == len(t) == 4 and h[:3] == t[:3] and all(t) and all(h),
                    "teacher and reference rows misaligned")
            questions.write(b"\t".join(t[:3]) + b"\n")
            if t[3] != b"!":
                out.write(row)
                if t[3] == b"-":
                    no += 1
                else:
                    yes += 1
        require(not labels.read(1), "unexpected teacher rows")
    require(yes > 0, "no usable positive labels")
    return dict(answered=yes, abstained=no, unusable=n - yes - no)


def estimate(a, info, fit_ms, evaluation_ms, dev_count):
    """Padded extrapolation + allowance for second load, codes, scoring and I/O."""
    rows, generation = info["rows"], info["cumulative_generation_ms"]
    require(rows > 0 and generation > 0, "no measurable teacher throughput")
    teacher = generation * (a.count - a.smoke_rows) // rows
    fit = max(fit_ms * a.count // a.smoke_rows, 720_000 * a.count // 32768)
    evaluate = max(evaluation_ms * dev_count // a.smoke_rows, 480_000 * dev_count // 11873)
    return dict(teacher_ms=teacher, fit_ms=fit, evaluation_ms=evaluate,
                remaining_ms=5 * (teacher + fit + evaluate) // 4 + 420_000)


def memory_kib(pid):
    try:
        for row in Path(f"/proc/{pid}/status").read_text().splitlines():
            if row.startswith("VmHWM:"):
                return int(row.split()[1])
    except ProcessLookupError:
        pass
    except FileNotFoundError:
        pass
    return 0


class Job:
    def __init__(self, a, lock):
        self.a, self.lock = a, lock
        self.start = ms()
        self.path = a.out / "run.json"
        config = configuration(a)
        self.state = dict(config=config, spent_ms=0, completed={}, peak_rss_kib=0)
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
            require(self.state["config"] == config, "resume settings or inputs changed")
        else:
            require(not any(a.out.iterdir()), "choose an empty run directory")
        self.previous = self.state["spent_ms"]
        self.fixed = size(a.model) + sum(f.stat().st_size for f in
                                         (a.base, a.train, a.dev, a.world, a.eval))
        self.remaining = self.start + 1000 * a.seconds - self.previous
        self.env = dict(os.environ, HF_HOME=str(a.out / "hf"), HF_HUB_OFFLINE="1",
                        TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                        XDG_CACHE_HOME=str(a.out / "cache"), TMPDIR=str(a.out),
                        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

    def save(self, status="running"):
        self.state.update(status=status, spent_ms=self.previous + ms() - self.start)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, sort_keys=True, indent=2) + "\n")
        tmp.replace(self.path)

    def guard(self, child=0):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + max(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, memory_kib(child) if child else 0)
        self.state.update(peak_rss_kib=max(self.state["peak_rss_kib"], peak),
                          bytes=self.fixed + size(self.a.out))
        require(peak < 16 * GIB // 1024, "host RAM limit")
        require(self.state["bytes"] < 19_800_000_000, "file budget")
        if ms() >= self.remaining - 2000:
            raise TimeoutError("time limit")

    def run(self, name, command, outputs, *, stdout=None, teacher=False):
        self.guard()
        done = self.state["completed"]
        if name in done:
            require([digest(f) for f in outputs] == done[name]["sha256"], "checkpoint changed")
            return done[name]["ms"]
        self.state["stage"] = name
        print(name, flush=True)
        self.save()
        start = ms()
        update = start
        with (self.a.out / (name + ".log")).open("wb") as log, \
                (stdout or Path(os.devnull)).open("wb") as dest:
            proc = sp.Popen(command, stdout=dest if stdout else log, stderr=log, env=self.env,
                            start_new_session=True, pass_fds=(self.lock.fileno(),))
            try:
                while proc.poll() is None:
                    self.guard(proc.pid)
                    if not teacher and ms() - start >= 1_740_000:
                        raise TimeoutError("CPU stage exceeded checkpoint interval")
                    if ms() - update >= 5000:
                        self.save()
                        update = ms()
                    time.sleep(0.25)
                require(proc.returncode == 0, f"{name} failed, see local log")
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        self.guard()
        elapsed = ms() - start
        done[name] = dict(ms=elapsed, sha256=[digest(f) for f in outputs])
        self.save()
        return elapsed

    def learn(self, smoke):
        a, d = self.a, self.a.out
        data, teacher = d / "data", d / "teacher"
        prefix = "smoke_" if smoke else ""
        n = a.smoke_rows if smoke else a.count
        answers, codes = teacher / "answers.tsv", teacher / "codes.tsv"
        summary = teacher / "teacher.json"
        cmd = [sys.executable, HERE / "teacher.py", "--model", a.model, "--input",
               data / "train.tsv", "--out", teacher, "--batch", str(a.batch)]
        self.run(prefix + "teacher", cmd + (["--limit", str(n)] if smoke else []),
                 [summary, answers, codes], teacher=True)
        info = json.loads(summary.read_text())
        require(info["status"] == "complete" and info["rows"] == n and info["total"] == a.count
                and info["words"] > 0 and codes.stat().st_size, "incomplete teacher output")
        require(0 < info["peak_allocated_bytes"] <= info["peak_reserved_bytes"] <= 20 * GIB,
                "GPU limit or missing measurements")
        gold, sample = d / (prefix + "matched.tsv"), d / (prefix + "questions.tsv")
        counts = match(data / "human.tsv", answers, gold, sample, n)
        require(all(info[k] == v for k, v in counts.items()), "teacher counts inconsistent")
        fields = ("rows", "words", "answered", "abstained", "unusable", "peak_reserved_bytes",
                  "peak_allocated_bytes", "generated_rows", "generation_ms", "cumulative_generation_ms")
        self.state[prefix + "teacher"] = {k: info[k] for k in fields}
        fits, models = 0, []
        for name, labels, vocab in [("student", answers, codes), ("surface", answers, "-"),
                                    ("human", gold, "-"), ("no_walk", answers, codes)]:
            model = d / (prefix + name + ".csw")
            action = "distill-flat" if name == "no_walk" else "distill"
            fits += self.run(prefix + name, [a.world, action, a.base, model, labels, vocab], [model])
            models.append(model)
        pred = d / (prefix + "predictions.tsv")
        questions = sample if smoke else data / "dev.tsv"
        duration = self.run(prefix + "evaluate", [a.eval, *models, questions], [pred], stdout=pred)
        with pred.open("rb") as results, questions.open("rb") as inputs:
            require(results.readline() == HEADER, "unexpected evaluation header")
            for row, expected in zip(results, inputs, strict=True):
                fields = row.rstrip(b"\n").split(b"\t")
                require(len(fields) == 7 and all(fields) and fields[0] == expected.split(b"\t", 1)[0],
                        "missing or misaligned predictions")
        if smoke:
            with (data / "dev.tsv").open("rb") as dev:
                forecast = estimate(a, info, fits, duration, sum(1 for _ in dev))
            self.state["forecast"] = forecast
            print(json.dumps(forecast), flush=True)
        else:
            metrics = d / "metrics.json"
            self.run("score", [sys.executable, HERE / "score.py", "--gold", data / "dev.json",
                               "--pred", pred, "--out", metrics], [metrics])
            require(bool(json.loads(metrics.read_text())), "empty metrics")

    def execute(self):
        a, data = self.a, self.a.out / "data"
        try:
            self.run("prepare", [sys.executable, HERE / "dataset.py", "--train", a.train, "--dev",
                     a.dev, "--out", data, "--count", str(a.count)],
                     [data / f for f in ("train.tsv", "human.tsv", "dev.tsv", "dev.json", "dataset.json")])
            if "forecast" not in self.state:
                self.learn(True)
                self.save()
            if "permitted" not in self.state:
                if ms() + self.state["forecast"]["remaining_ms"] >= self.remaining:
                    self.save("over_budget")
                    return 2
                if a.smoke_only:
                    self.save("smoke_complete")
                    return 0
                self.state["permitted"] = True
                self.save()
            require(not a.smoke_only, "full job already started")
            self.learn(False)
            self.guard()
            self.save("complete")
            return 0
        except BaseException as exc:
            self.save("timeout" if isinstance(exc, TimeoutError) else
                      "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
            raise


def interrupt(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    args = options()
    args.out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, interrupt)
    with Path("runs/.distill.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(Job(args, handle).execute())
