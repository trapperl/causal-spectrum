"""155 on Linux. Freeze one 154 seed-22 player, train once, test four readouts.

The C++ trainer receives the local 154 model, an empty destination and the
budget only. Published scores and match records are external comparisons.
Run the replay audit separately after the complete sweep.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import platform
import re
import signal
import subprocess
import time

# Reuse the previous job's integer data checks, atomic summary writes, process
# groups with a 25-minute limit, and half-point bookkeeping.
if __package__:
    from . import chess_repair_run as shared
else:
    import chess_repair_run as shared

require = shared.require
read = shared.read
write = shared.write
NS = shared.NS
LIMIT = 13800
CHUNK = 8
SEED = 15522
SMOKE_SEED = 19055
CONTROLS = ("single", "immediate")
BASELINES = (*CONTROLS, "base")
ARMS = ("full", *BASELINES)
HERE = Path(__file__).resolve().parent
REFEREE = HERE / "chess_joint_match.js"
HISTORY = HERE.parent / "results/154-chess-repair/summary.json"
OPENINGS = shared.OPENINGS


def directory(out, arm):
    return out / ("matches" if arm == "full" else f"matches-{arm}")


def schedule(out):
    # Same historical opening blocks and colors. Two chunks for each of
    # four players launch together at each rating. Skills follow separately.
    for setting in ("elo:1320", "elo:1400", "elo:1500", "elo:1600", "elo:1700",
                    "skill:0", "skill:3", "skill:5"):
        first = shared.OLD[setting][0]
        arms = ARMS if setting.startswith("elo:") else ("full",)
        stride = CHUNK * (8 // len(arms))
        for begin in range(first, first + 64, stride):
            yield [(arm, setting, k, directory(out, arm) /
                    f"{setting.replace(':', '-')}-{k:03}.json")
                   for k in range(begin, begin + stride, CHUNK) for arm in arms]


def train(args, seed, seconds, deadline):
    folder = args.out / f"run{seed}"
    folder.mkdir()
    cmd = [args.exe, "train", folder, args.base_model, str(seconds), "13", "2", str(seed)]
    elapsed = shared.parallel([cmd], deadline, training=True)
    t = read(folder / "training.json")
    require((t["seed"], t["threads"], t["depth"]) == (seed, 13, 2)
            and t["seconds"] >= seconds and t["rounds"] > 0 and t["games"] > 0
            and (folder / "best.txt").stat().st_size > 0, "invalid training output")
    return {str(seed): t}, elapsed


def match(args, arm, setting, first, path, count=CHUNK, seed=SEED):
    return ["node", REFEREE, args.exe, args.out / f"run{seed}/best.txt", args.stockfish,
            setting, str(first), str(count), path, arm]


def validate(path, arm, setting, first, count, starts):
    row = read(path)
    games = row.pop("games")
    require(row["stockfish"] == "Stockfish 19" and row["arm"] == arm
            and row["setting"] == setting and row["first"] == first
            and row["count"] == count and len(games) == 2 * count, "wrong match block")
    results, endings = Counter(), Counter()
    plies = 0
    for i, g in enumerate(games):
        k, side = first + i // 2, 1 - 2 * (i % 2)
        opening = starts[k]["moves"]
        moves = g["moves"]
        require((g["k"], g["side"]) == (k, side) and g["winner"] in (-1, 0, 1)
                and len(moves) > len(opening) and moves[:len(opening)] == opening,
                "bad opening or color")
        results[side * g["winner"]] += 1
        endings[g["reason"]] += 1
        plies += len(moves)
    require([row[k] for k in shared.WDL] == [results[1], results[0], results[-1]]
            and row["plies"] == plies and row["endings"] == dict(endings)
            and 0 <= row["foreseen"] <= row["replies"] <= plies, "bad totals")
    return row


def digests(*paths):
    result = []
    for path in paths:
        with path.open("rb") as f:
            result.append(hashlib.file_digest(f, "sha256").hexdigest())
    return result


def inputs(args):
    return digests(args.exe, args.base_model, args.stockfish, REFEREE, OPENINGS, HISTORY)


def compare(results):
    # All historical comparisons refer to the repaired 154 player itself,
    # never the original 30-value engine stored inside 154's comparison rows.
    history = read(HISTORY)
    require(history["status"] == "complete" and history["player"]["seed"] == 22
            and history["rated"]["points_x2"] == 635, "wrong historical comparison")
    for arm, result in results.items():
        require(result["games"] == (1024 if arm == "full" else 640), "missing matches")
        for setting, totals in result["settings"].items():
            old = history["settings"][setting]
            require(totals["games"] == old["games"] == 128, "incomplete setting")
            shared.compare(totals, [old[k] for k in shared.WDL])
        rated = shared.aggregate([t for s, t in result["settings"].items() if s.startswith("elo:")])
        require(rated["games"] == 640, "missing rated games")
        shared.compare(rated, [history["rated"][k] for k in shared.WDL])
        result["rated"] = rated
    state = results["full"]
    state["matched_rated_total"] = state["rated"]["delta_x2"] >= 0
    for arm in BASELINES:
        results[arm]["repair_minus_baseline_x2"] = (
            state["rated"]["points_x2"] - results[arm]["rated"]["points_x2"])
    state["beat_both"] = all(results[a]["repair_minus_baseline_x2"] > 0 for a in CONTROLS)
    state["beat_base"] = results["base"]["repair_minus_baseline_x2"] > 0


def sweep(args, state, starts, deadline, checkpoint):
    completed = state.get("total_games", 0)
    results = {"full": state, **state["baselines"]}
    rows = {arm: {} for arm in ARMS}
    games = 0
    for block in schedule(args.out):
        jobs = [match(args, *spec) for spec in block if not spec[-1].exists()]
        require(not jobs or games >= completed, "missing completed match")
        require(args.resume or len(jobs) == len(block), "unexpected existing match")
        if jobs:
            shared.parallel(jobs, deadline)
        for arm, setting, first, path in block:
            row = validate(path, arm, setting, first, CHUNK, starts)
            rows[arm].setdefault(setting, []).append(row)
            games += 2 * CHUNK
        if games >= completed:
            for arm, result in results.items():
                result["settings"] = {s: shared.aggregate(rr) for s, rr in rows[arm].items()}
                result["games"] = sum(t["games"] for t in result["settings"].values())
            state["total_games"] = games
            checkpoint("matches")
    require(games == 2944, "incomplete sweep")
    compare(results)


def run(args, state):
    start = time.monotonic_ns()
    summary = args.out / "summary.json"
    frozen = args.out / "frozen.json"
    model = args.out / f"run{SEED}/best.txt"
    spent = state.get("elapsed_seconds", 0)
    deadline = start + (LIMIT - spent) * NS

    def checkpoint(phase):
        state["phase"] = phase
        state["elapsed_seconds"] = spent + (time.monotonic_ns() - start + NS - 1) // NS
        write(summary, state)

    try:
        # The opening source also has unused historical decimals. Leave those as text.
        starts = json.loads(OPENINGS.read_text(), parse_float=str)["starts"]["selected"]
        state["status"] = "running"
        if not args.resume:
            source = inputs(args)
            checkpoint("smoke")
            trials, train_seconds = train(args, SMOKE_SEED, 4, deadline)
            path = args.out / "smoke.json"
            smoke = match(args, "full", "elo:1320", 0, path, 2, SMOKE_SEED)
            duration = shared.parallel([smoke], deadline)
            validate(path, "full", "elo:1320", 0, 2, starts)
            # 2,944 games / 8 workers / 4 timed games = 92. Allow twice that
            # projection for contention and differences in game length.
            estimate = 900 + 2 * train_seconds + 2 * 92 * duration
            state["smoke"] = dict(training=trials, training_seconds=train_seconds, games=4,
                                  match_seconds=duration, estimated_remaining_seconds=estimate)
            checkpoint("preflight")
            require(estimate + state["elapsed_seconds"] <= LIMIT, "time estimate over limit")
            require(inputs(args) == source, "input changed during smoke")
            checkpoint("training")
            state["training"], state["training_seconds"] = train(args, SEED, 900, deadline)
            for arm in ARMS:
                directory(args.out, arm).mkdir()
            write(frozen, dict(inputs=source, model=digests(model), expires=time.time_ns()
                               + max(0, deadline - time.monotonic_ns())))
            state["baselines"] = {a: {} for a in BASELINES}
            state["total_games"] = 0
        pinned = read(frozen)
        if args.resume:
            state["resumes"] += 1
            # A previous hard stop may have missed its last checkpoint.
            # Elapsed wall time can only shorten the remaining allowance.
            deadline = min(deadline, time.monotonic_ns() + pinned["expires"] - time.time_ns())
        require(deadline > time.monotonic_ns(), "match budget expired")
        require(inputs(args) == pinned["inputs"] and digests(model) == pinned["model"],
                "input or player changed")
        checkpoint("matches")
        sweep(args, state, starts, deadline, checkpoint)
        require(inputs(args) == pinned["inputs"] and digests(model) == pinned["model"],
                "input or player changed")
        state["status"] = "complete"
        checkpoint("matches")
    except BaseException as error:
        resumable = (isinstance(error, (InterruptedError, KeyboardInterrupt))
                     and state.get("phase") == "matches" and time.monotonic_ns() < deadline)
        state["status"] = "stopped" if resumable else "failed"
        checkpoint(state.get("phase", "setup"))
        raise


def timed_out(*_):
    raise TimeoutError("stage exceeded its time limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--stockfish", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require(re.fullmatch("[a-f0-9]{40}", args.revision), "full pinned revision required")
    args.exe = args.exe.resolve(strict=True)
    args.stockfish = args.stockfish.resolve(strict=True)
    args.base_model = args.base_model.resolve(strict=True)
    require(args.base_model.stat().st_size > 0, "missing base model")
    if not args.resume:
        args.out.mkdir(parents=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            state = read(args.out / "summary.json")
            require(state["revision"] == args.revision and state["status"] in ("stopped", "running")
                    and state["phase"] == "matches" and str(SEED) in state["training"],
                    "only interrupted matches at this revision can resume")
        else:
            state = dict(revision=args.revision, python=platform.python_version(), games=0,
                         node=subprocess.check_output(["node", "--version"], text=True).strip(),
                         player=dict(seed=SEED, depth=4, threads=1, base_seed=22, base_study=154),
                         stockfish=dict(version="19", ms_per_move=50, threads=1, hash_mib=16),
                         resumes=0)
        signal.signal(signal.SIGTERM, shared.interrupt)
        signal.signal(signal.SIGALRM, timed_out)
        run(args, state)


if __name__ == "__main__":
    main()
