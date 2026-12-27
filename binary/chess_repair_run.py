"""Run the 154 training pair, the eight historical settings and matched controls.

The tests, pinned checkout and final replay audit are separate commands.
Training never receives an opening file, a match record or Stockfish output.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import time


HERE = Path(__file__).resolve().parent
REFEREE = HERE / "chess_repair_match.js"
OPENINGS = HERE.parent / "results/spectrum/echo/fresh.json"
LIMIT = 13800
NS = 1_000_000_000
CHUNK = 8
WDL = ("wins", "draws", "losses")
CONTROLS = ("single", "shuffle")
BASELINES = (*CONTROLS, "original")
ARMS = ("real", *BASELINES)
# Opening block and original W/D/L from results/play-and-tell/chess.json.
OLD = {
    "skill:0": (0, 103, 4, 21), "skill:3": (0, 21, 3, 104),
    "skill:5": (0, 13, 3, 112), "elo:1320": (0, 103, 1, 24),
    "elo:1400": (64, 96, 3, 29), "elo:1500": (64, 78, 5, 45),
    "elo:1600": (64, 53, 1, 74), "elo:1700": (64, 38, 2, 88),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def reject_decimal(_):
    raise ValueError("expected integer data")


def read(path):
    return json.loads(path.read_text(), parse_float=reject_decimal, parse_constant=reject_decimal)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def interrupt(*_):
    raise InterruptedError("time or operator stop")


def parallel(commands, deadline, *, training=False):
    """Give each job a process group so interrupting Node also stops both players."""
    start = time.monotonic_ns()
    remaining = (deadline - start) // NS
    if remaining <= 0:
        interrupt()
    # No training pair or match chunk should take 25 minutes.
    signal.alarm(min(1500, remaining))
    children = {}
    try:
        for cmd in commands:
            # No inherited worker settings or model paths for the C++ trainer.
            child = subprocess.Popen(cmd, start_new_session=True,
                                     env={"LC_ALL": "C"} if training else None)
            children[child.pid] = child
        while children:
            pid, status = os.waitpid(-1, 0)
            child = children[pid]
            child.returncode = os.waitstatus_to_exitcode(status)
            if child.returncode:
                raise RuntimeError(f"child exit {child.returncode}")
            del children[pid]
    finally:
        signal.alarm(0)
        for child in children.values():
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
    return (time.monotonic_ns() - start + NS - 1) // NS


def train(args, smoke, deadline):
    seeds, seconds = ((19021, 19022), 4) if smoke else ((21, 22), 900)
    jobs = []
    for seed in seeds:
        folder = args.out / f"run{seed}"
        folder.mkdir()
        jobs.append([args.exe, "train", folder, str(seconds), "13", "2", str(seed)])
    elapsed = parallel(jobs, deadline, training=True)
    results = {}
    for seed in seeds:
        folder = args.out / f"run{seed}"
        t = read(folder / "training.json")
        require((t["seed"], t["threads"], t["depth"]) == (seed, 13, 2)
                and t["seconds"] >= seconds and t["rounds"] > 0 and t["games"] > 0
                and 0 < t["coarse_classes"] <= t["fine_classes"] <= t["addresses"]
                and (folder / "best.txt").stat().st_size > 0, "invalid training output")
        results[str(seed)] = t
    return results, elapsed


def directory(out, arm):
    return out / ("matches" if arm == "real" else f"matches-{arm}")


def schedule(out):
    # One rated setting at a time, eight workers. Each of the two opening
    # chunks starts concurrently on all four players. Only the repair faces
    # the separate skill settings, after every rated match.
    for rated in (True, False):
        for setting, (base, *_) in OLD.items():
            if setting.startswith("elo:") != rated:
                continue
            arms = ARMS if rated else ("real",)
            jobs = []
            for first in range(base, base + 64, CHUNK):
                name = f"{setting.replace(':', '-')}-{first:03}.json"
                for arm in arms:
                    jobs.append((arm, setting, first, directory(out, arm) / name))
                if len(jobs) == 8:
                    yield jobs
                    jobs = []
            require(not jobs, "unbalanced schedule")


def match(args, arm, setting, first, path, count=CHUNK, seed=22):
    exe, model = args.exe, args.out / f"run{seed}/best.txt"
    if arm == "original":
        exe, model = args.original_exe, args.original_model
    suffix = [arm] if arm in CONTROLS else []
    return ["node", REFEREE, exe, model, args.stockfish, setting,
            str(first), str(count), path, *suffix]


def validate(path, setting, first, count, starts, arm="real"):
    chunk = read(path)
    games = chunk["games"]
    require(chunk["stockfish"] == "Stockfish 19" and chunk["setting"] == setting
            and chunk.get("arm") == (arm if arm in CONTROLS else None)
            and chunk["first"] == first and chunk["count"] == count
            and len(games) == 2 * count, "wrong match block")
    results, endings = Counter(), Counter()
    plies = 0
    for i, g in enumerate(games):
        k, side = first + i // 2, 1 - 2 * (i % 2)
        opening = starts[k]["moves"]
        moves = g["moves"]
        require((g["k"], g["side"]) == (k, side) and g["winner"] in (-1, 0, 1)
                and len(moves) > len(opening) and moves[:len(opening)] == opening,
                "bad opening or color")
        plies += len(moves)
        results[side * g["winner"]] += 1
        endings[g["reason"]] += 1
    require([chunk[k] for k in WDL] == [results[1], results[0], results[-1]]
            and chunk["plies"] == plies and chunk["endings"] == dict(endings)
            and 0 <= chunk["foreseen"] <= chunk["replies"] <= plies, "bad totals")
    del chunk["games"]
    return chunk


def aggregate(rows):
    totals = {k: sum(row[k] for row in rows) for k in WDL + ("plies", "replies", "foreseen")}
    endings = Counter()
    for row in rows:
        endings.update(row["endings"])
    totals["endings"] = dict(endings)
    totals["games"] = sum(totals[k] for k in WDL)
    totals["points_x2"] = 2 * totals["wins"] + totals["draws"]
    return totals


def compare(totals, baseline):
    # Only compare complete, equally sized sets.
    old = dict(zip(WDL, baseline))
    old["points_x2"] = 2 * old["wins"] + old["draws"]
    totals["original"] = old
    totals["delta_x2"] = totals["points_x2"] - old["points_x2"]


def identity(args):
    # Bind resumed chunks to both frozen players. Keep these digests local.
    return [hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (args.exe, args.out / "run22/best.txt", args.original_exe, args.original_model)]


def sweep(args, state, starts, deadline, checkpoint):
    require(identity(args) == read(args.out / "frozen.json"), "changed player")
    checkpoint("matches")
    completed = state.get("total_games", 0)
    results = {"real": state, **state["baselines"]}
    rows = {arm: {} for arm in ARMS}
    games = 0
    for block in schedule(args.out):
        jobs = [match(args, *spec) for spec in block if not spec[-1].exists()]
        require(not jobs or games >= completed, "missing completed block")
        if jobs:
            parallel(jobs, deadline)
        for arm, setting, first, path in block:
            chunk = validate(path, setting, first, CHUNK, starts, arm)
            rows[arm].setdefault(setting, []).append(chunk)
            games += 2 * CHUNK
        if games >= completed:
            for arm, result in results.items():
                result["settings"] = {s: aggregate(rr) for s, rr in rows[arm].items()}
                result["games"] = sum(t["games"] for t in result["settings"].values())
            state["total_games"] = games
            checkpoint("matches")
    require(identity(args) == read(args.out / "frozen.json"), "changed player")
    require(games == 2944, "incomplete sweep")
    for arm, result in results.items():
        require(result["games"] == (1024 if arm == "real" else 640), "missing matches")
        for s, totals in result["settings"].items():
            require(totals["games"] == 128, "missing setting")
            compare(totals, OLD[s][1:])
        rated = aggregate([t for s, t in result["settings"].items() if s.startswith("elo:")])
        require(rated["games"] == 640, "missing rated matches")
        compare(rated, (368, 12, 260))
        result["rated"] = rated
    # Historical delta and simultaneous controls answer different questions.
    state["matched_rated_total"] = state["rated"]["delta_x2"] >= 0
    for arm in BASELINES:
        baseline = results[arm]
        baseline["repair_minus_baseline_x2"] = (
            state["rated"]["points_x2"] - baseline["rated"]["points_x2"])
    state["beat_both"] = all(results[a]["repair_minus_baseline_x2"] > 0 for a in CONTROLS)
    state["beat_original"] = results["original"]["repair_minus_baseline_x2"] > 0


def run(args, state):
    summary = args.out / "summary.json"
    start = time.monotonic_ns()
    spent = state.get("elapsed_seconds", 0)
    deadline = start + (LIMIT - spent) * NS

    def checkpoint(phase):
        state["phase"] = phase
        state["elapsed_seconds"] = spent + (time.monotonic_ns() - start + NS - 1) // NS
        write(summary, state)

    try:
        # The same file contains old ratings. Leave those unused decimals as text.
        starts = json.loads(OPENINGS.read_text(), parse_float=str)["starts"]["selected"]
        state["status"] = "running"
        if "smoke" not in state:
            checkpoint("smoke")
            trials, train_seconds = train(args, True, deadline)
            path = args.out / "smoke.json"
            duration = parallel([match(args, "real", "elo:1320", 0, path, 2, 19022)], deadline)
            validate(path, "elo:1320", 0, 2, starts)
            # 2,944 games / 8 workers / 4 timed games = 92.
            # Budget twice the projected match time for contention and game length.
            estimate = 900 + 2 * train_seconds + duration * 92 * 2
            state["smoke"] = dict(training=trials, training_seconds=train_seconds,
                                  match_seconds=duration, games=4, estimated_remaining_seconds=estimate)
            checkpoint("preflight")
            require(estimate + state["elapsed_seconds"] <= LIMIT, "time estimate over limit")
        if "training" not in state:
            checkpoint("training")
            state["training"], state["training_seconds"] = train(args, False, deadline)
            for arm in ARMS:
                directory(args.out, arm).mkdir()
            write(args.out / "frozen.json", identity(args))
            state["baselines"] = {a: {} for a in BASELINES}
            state["total_games"] = 0
        sweep(args, state, starts, deadline, checkpoint)
        state["status"] = "complete"
        checkpoint("matches")
    except BaseException as error:
        state["status"] = "stopped" if isinstance(error, (InterruptedError, KeyboardInterrupt)) else "failed"
        checkpoint(state.get("phase", "setup"))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--original-exe", type=Path, required=True)
    parser.add_argument("--original-model", type=Path, required=True)
    parser.add_argument("--stockfish", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require(re.fullmatch("[a-f0-9]{40}", args.revision), "full pinned revision required")
    args.exe = args.exe.resolve(strict=True)
    args.original_exe = args.original_exe.resolve(strict=True)
    args.original_model = args.original_model.resolve(strict=True)
    require(not args.exe.samefile(args.original_exe) and args.original_model.stat().st_size > 0,
            "separate original player and frozen model required")
    if not args.resume:
        args.out.mkdir(parents=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            state = read(args.out / "summary.json")
            require(state["revision"] == args.revision and state["status"] in ("stopped", "running")
                    and state["phase"] == "matches" and "training" in state,
                    "only interrupted matches at this revision can resume")
        else:
            state = dict(revision=args.revision, python=platform.python_version(), games=0,
                         node=subprocess.check_output(["node", "--version"], text=True).strip(),
                         player=dict(seed=22, depth=4, threads=1),
                         stockfish=dict(version="19", ms_per_move=50, threads=1, hash_mib=16))
        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGALRM, interrupt)
        run(args, state)


if __name__ == "__main__":
    main()
