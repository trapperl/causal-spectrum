"""One offline Linux CPU job. Start in a clean pinned checkout. Never resume or retry."""
import argparse
import fcntl
import os
from pathlib import Path
import resource
import signal
import subprocess as sp
import sys
import time

from common import (ARMS, BLIND, FOLDS, HERE, PIN, ROOT, STUDENT, digest, hashes,
                    pack, read, require, write)
from legacy import git

LIMIT_MS = 1_800_000
SMOKE = 256
MIB = 1 << 20


def ms():
    return time.monotonic_ns() // 1_000_000


def forecast(elapsed_ms, smoke_ms, questions):
    # Time includes startup, baseline, instrumented read and up to four edits.
    # Charge an entire additional trace for every uninstrumented replay row.
    remaining = questions - SMOKE + 11873
    trace = (max(smoke_ms, 1) * remaining + SMOKE - 1) // SMOKE
    total = elapsed_ms + (5 * trace + 3) // 4 + 300_000
    return dict(smoke_rows=SMOKE, smoke_ms=smoke_ms, trace_equivalents_left=remaining,
                read_ms=trace, other_ms=300_000, total_ms=total, permitted=total < LIMIT_MS)


def rss_kib(pid):
    """Monitor the worker and its children, including compiler and forest."""
    base = Path("/proc") / str(pid)
    try:
        children = (base / "task" / str(pid) / "children").read_text().split()
        status = (base / "status").read_text().splitlines()
    except (FileNotFoundError, ProcessLookupError):
        return 0
    own = next((int(line.split()[1]) for line in status if line.startswith("VmHWM:")), 0)
    return own + sum(rss_kib(int(child)) for child in children)


def size(out):
    total = 0
    for path in out.rglob("*"):
        try:
            total += path.stat().st_size
        except FileNotFoundError:
            # The compiler and atomic writes remove their temporary files.
            continue
    return total


def check_pin(pin):
    require(len(pin) == 40 and git("rev-parse", "HEAD").decode().strip() == pin,
            "wrong revision")
    require(not git("status", "--porcelain", "--untracked-files=no"),
            "tracked files changed")
    # Refuse local shadow modules, even if ignored by Git.
    source = [p.relative_to(HERE.parent) for glob in ("*.py", "*.h", "*.cpp")
              for p in HERE.glob(glob)]
    source += [p.relative_to(HERE.parent) for p in HERE.parent.glob("*.h")]
    source += list(map(Path, ("../context/mass.h", "Makefile", "distill/score.py", "distill/dataset.py")))
    for path in source:
        real = HERE.parent / path
        require(real.resolve() == Path(os.path.abspath(real)), "linked source")
        saved = real.resolve().relative_to(ROOT)
        require(git("show", f"{pin}:{saved}") == real.read_bytes(), "unpinned source")
    return hashes(HERE.parent, sorted(source))


class Job:
    def __init__(self, out, pin, start):
        self.out, self.start = out, start
        self.info = dict(commit=pin, original=PIN, python=sys.version.split()[0],
                         seeds=dict(bootstrap=166, titles=166, forest=165), limit_ms=LIMIT_MS,
                         status="running", stage="preflight", peak_kib=0, stages_ms={}, support={})
        self.env = dict(os.environ, TMPDIR=str(out / "tmp"), PYTHONDONTWRITEBYTECODE="1",
                        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")

    def save(self):
        self.info["elapsed_ms"] = ms() - self.start
        for name in (*FOLDS, "dev"):
            file = self.out / (name + ".support")
            if file.exists():
                self.info["support"][name] = read(file)
        write(self.out / "progress.json", self.info)

    def guard(self, pid=None):
        used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + max(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, rss_kib(pid) if pid else 0)
        self.info["peak_kib"] = max(self.info["peak_kib"], used)
        self.info["new_bytes"] = size(self.out)
        if ms() - self.start >= LIMIT_MS - 2500:
            raise TimeoutError
        if used >= 8 * MIB or self.info["new_bytes"] >= 980_000_000:
            raise MemoryError

    def stage(self, name, cmd, stdin=None, stdout=None):
        self.info["stage"] = name
        self.save()
        self.guard()
        print(name, flush=True)
        start = ms()
        with (self.out / "local.log").open("ab") as log:
            proc = sp.Popen(cmd, stdin=stdin or sp.DEVNULL, stdout=stdout or log, stderr=log,
                            env=self.env, start_new_session=True)
            try:
                update = start
                while proc.poll() is None:
                    self.guard(proc.pid)
                    if ms() - update >= 5000:
                        self.save()
                        update = ms()
                    try:
                        proc.wait(timeout=0.2)
                    except sp.TimeoutExpired:
                        pass
                require(proc.returncode == 0, "stage failed")
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
        elapsed = ms() - start
        self.info["stages_ms"][name] = elapsed
        self.guard()
        self.save()
        return elapsed

    def worker(self, script, action, *args):
        return self.stage(script + "_" + action,
                          [sys.executable, "-B", HERE / (script + ".py"), action, self.out, *args])

    def trace(self, fold):
        target = self.out / (fold + ".trace")
        with (self.out / (fold + ".tsv")).open("rb") as inp, target.open("xb") as output:
            return self.stage("trace_" + fold, [self.out / "bin/trace", STUDENT], inp, output)

    def smoke(self, questions):
        out = self.out
        with (out / "discover.tsv").open("rb") as data, (out / "smoke.tsv").open("xb") as sample, \
                (out / "rest.tsv").open("xb") as rest:
            for i, line in enumerate(data):
                (sample if i < SMOKE else rest).write(line)
        elapsed = self.trace("smoke")
        # Validate the whole trace schema before advancing, without truth.
        import policy
        require(len(policy.observations(out, "smoke")) == SMOKE, "incomplete smoke")
        result = forecast(ms() - self.start, elapsed, questions)
        self.info["forecast"] = result
        self.save()
        print(pack(result), flush=True)
        if not result["permitted"]:
            return False
        self.worker("legacy", "replay")
        self.trace("rest")
        with (out / "discover.trace").open("xb") as stream:
            for prefix in ("smoke", "rest"):
                stream.write((out / (prefix + ".trace")).read_bytes())
        return True

    def freeze(self, source, binaries):
        out = self.out
        paths = ["legacy.json", "replay.json", "pool.json", "frozen.json", "rankings.json",
                 "cuts.json", "forest.dat", "discover.truth", "count.truth", "calibrate.truth"]
        paths += [n + ext for n in (*FOLDS, "dev") for ext in (".tsv", ".trace")]
        paths += [arm + ".pred" for arm in (*ARMS, "165")]
        require(hashes(HERE.parent, source) == source and hashes(out, binaries) == binaries,
                "changed build")
        locked = dict(commit=self.info["commit"], source=source, files={**binaries, **hashes(out, paths)})
        write(out / "lock.json", locked)
        self.info["lock_sha256"] = digest(out / "lock.json")
        self.info["predictions"] = {key: value for key, value in locked["files"].items()
                                    if key.endswith(".pred")}
        self.save()

    def execute(self):
        out = self.out
        source = check_pin(self.info["commit"])
        self.info["compiler"] = sp.check_output(["g++", "-dumpfullversion"], text=True).strip()
        self.stage("fixtures", ["make", "-j2", "-C", "binary/world", "CXX=g++",
                                "OUT=" + str(out / "bin"), "evidence-check"])
        binaries = hashes(out, ["bin/trace", "bin/forest"])
        self.info["build"] = binaries
        self.worker("legacy", "verify")
        self.info["verified_manifest_sha256"] = digest(out / "legacy.json")
        self.worker("pool", "eligibility")
        self.worker("pool", "inventory")
        pool = self.info["inventory"] = read(out / "pool.json")
        self.save()
        print(pack(pool), flush=True)
        require(all(pool["folds"][n]["articles"] >= 20 and pool["folds"][n]["questions"] >= 750
                    for n in FOLDS[:3]), "insufficient pool")
        if not self.smoke(pool["pool"] + pool["folds"]["dev"]["questions"]):
            return "over_budget"
        self.trace("count")
        self.worker("pool", "fit")
        self.worker("policy", "fit")
        self.trace("calibrate")
        self.worker("pool", "thresholds")
        self.worker("policy", "calibrate")
        for name in BLIND:
            self.trace(name)
        self.worker("policy", "predict")
        self.freeze(source, binaries)
        self.worker("policy", "score", self.info["lock_sha256"])
        self.info["stage"] = "finalize"
        require(check_pin(self.info["commit"]) == source, "revision changed")
        self.guard()
        result = read(out / "scores.json")
        self.info["verified"] = {k: v for k, v in read(out / "legacy.json").items()
                                 if k.startswith("job/")}
        # Keep space for a separate report of up to 64 KiB.
        require(len(pack(result).encode()) + len(pack(self.info).encode()) < 900_000,
                "public summary too large")
        self.guard()
        self.info["status"] = "complete"
        self.save()
        write(out / "metrics.json", dict(run=self.info, **result))
        return "complete"


def stop(*_):
    raise KeyboardInterrupt


def main():
    start = ms()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0")
    out = args.out.resolve()
    require(Path.cwd() == ROOT and out == ROOT / "runs/166-evidence"
            and args.out.absolute() == out and not out.exists(), "use a fresh output directory")
    out.mkdir()
    (out / "tmp").mkdir()
    signal.signal(signal.SIGTERM, stop)
    job = Job(out, args.commit, start)
    with (out / "active").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            job.info["status"] = job.execute()
        except BaseException as exc:
            job.info["status"] = ("timeout" if isinstance(exc, TimeoutError) else
                                  "resource_limit" if isinstance(exc, MemoryError) else
                                  "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
            with (out / "local.log").open("a") as log:
                print(type(exc).__name__, str(exc), file=log)
        job.save()
        print(pack(dict(status=job.info["status"], stage=job.info["stage"])), flush=True)
        return 0 if job.info["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
