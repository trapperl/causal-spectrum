"""Single guarded 182 CPU scan. No model execution or subsequent phase."""
import argparse
from pathlib import Path
import signal
import time

from . import guard, scan


def _timeout(*_):
    raise TimeoutError


def launch(job, seconds):
    try:
        job.m["time_limit_s"] = seconds
        signal.signal(signal.SIGALRM, _timeout)
        left = min(seconds, guard.QUICK_S, guard.LIMIT_S-job.m["prior_s"])
        left -= time.monotonic() - job.start
        if left <= 0:
            raise TimeoutError
        signal.setitimer(signal.ITIMER_REAL, left)
        scan.run(job, guard.SOURCE, guard.RESIDENT)
        job.save("checked")
        return 0
    except BaseException as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        job.m["failure"] = type(exc).__name__
        if not job.finished:
            job.save("time_stop" if isinstance(exc, TimeoutError) else "failed")
        return 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        job.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", required=True)
    parser.add_argument("--seconds", type=int, required=True)
    args = parser.parse_args()
    if not 0 < args.seconds <= guard.QUICK_S:
        parser.error("invalid CPU time limit")
    guard.preflight(args.pin, args.out)
    return launch(guard.Job(args.out, args.pin), args.seconds)


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        print("182 stopped", type(exc).__name__)
        code = 1
    raise SystemExit(code)
