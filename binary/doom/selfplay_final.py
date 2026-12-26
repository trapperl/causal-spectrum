"""Score fixed button plans once on starts that practice never used.

Every plan plays every start through engine.Engine, one tic at a time. The
output holds seeds, endings and lengths only, never the buttons.
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

from .engine import Engine


def _open(iwad):
    global _ENGINE
    _ENGINE = Engine(iwad, skill=1).__enter__()


def _play(job):
    arm, seed, plan = job
    _ENGINE.reset(seed)
    for step, move in enumerate(plan, 1):
        _, actual, status = _ENGINE.step(move)
        if set(actual) != set(move):
            raise RuntimeError("Control mismatch")
        if status != "playing":
            return arm, seed, status, step
    return arm, seed, "cut", len(plan)


def compare(rows, control, arm):
    """Count paired wins. Both plans must have played the same starts."""
    a, b = ({s: st == "exit" for n, s, st, _ in rows if n == name} for name in (control, arm))
    if a.keys() != b.keys():
        raise ValueError("Plans played different starts")
    return dict(games=len(a), control=sum(a.values()), arm=sum(b.values()),
                gained=sum(b[s] and not a[s] for s in a),
                lost=sum(a[s] and not b[s] for s in a),
                both=sum(a[s] and b[s] for s in a))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iwad", required=True, type=Path)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--first", required=True, type=int)
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("Already scored. Keep the first result.")
    plans = {name: [tuple(a) for a in json.loads(path.read_text())]
             for name, path in (("control", args.control), ("champion", args.plan))}
    jobs = [(name, args.first+i, plan) for i in range(args.games) for name, plan in plans.items()]
    with mp.get_context("spawn").Pool(args.workers, _open, (str(args.iwad),)) as pool:
        rows = sorted(pool.map(_play, jobs, chunksize=1))
    args.out.write_text(json.dumps(rows))
    print(compare(rows, "control", "champion"))


if __name__ == "__main__":
    main()
