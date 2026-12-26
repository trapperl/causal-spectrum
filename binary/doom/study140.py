"""Experiment 140. One private demonstration, matched controls, real E1M1 exits."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np

from . import demo140, experiment, stream
from .engine import Engine, VERSION
from .model import LEFT, RIGHT
from .navigation import Route


TRAIN = 13901000
CAP = 5250
TRIALS = (
    ("original", 14500001, ()), ("original", 14500002, ()),
    ("fresh", 14510001, ()), ("fresh", 14510002, ()),
    ("turned", 14510001, (LEFT,)), ("turned", 14510002, (RIGHT,)),
)


def train(engine, root, demo, deadline):
    # Fit the same practice blocks only once. No test observations are present.
    args = SimpleNamespace(out=root / "baseline", demos=demo.parent, resume=False,
                           seed=TRAIN, steps=4096, block=1024, test_steps=512,
                           skill=1, vision="grid", mute=False, fast=False,
                           episodes=0, merge=False)
    result = experiment.run(engine, args, deadline)
    old_path = args.out / "model.json"
    doc = stream.load(old_path)
    if doc["sources"][0] != stream.digest(demo) or not result["complete"]:
        raise RuntimeError("Training data changed")
    old = experiment.load_checkpoint(old_path, engine.wad_sha256)
    new = experiment.load_checkpoint(old_path, engine.wad_sha256)
    new.route = Route.fit(demo)
    path = root / "model.json"
    stream.save(path, dict(doc, model=new.to_dict()))
    reloaded = experiment.load_checkpoint(path, engine.wad_sha256)
    if stream.encode(new.to_dict()) != stream.encode(reloaded.to_dict()):
        raise RuntimeError("Route checkpoint changed during reload")
    info = dict(smoke=result["smoke"], stats=result["training"],
                training_seeds=[t["seed"] for t in result["train"]],
                validation_seed=result["validation"]["seed"],
                baseline_sha256=result["model_sha256"], model_sha256=stream.digest(path))
    return old, reloaded, info


def diagnostics(path, tape, forced):
    """Read executed moves after the trial. Do not count rejected route proposals."""
    counts = Counter()
    first_change = None
    same = longest = changed = 0
    previous = None
    with path.with_suffix(".jsonl").open(encoding="utf-8") as log:
        for index, line in enumerate(log):
            if index < forced:
                continue
            row = json.loads(line)
            step = index - forced
            move = tuple(row["actual"])
            expected = tape[step] if step < len(tape) else ()
            if move != expected:
                changed += 1
                if first_change is None:
                    first_change = step + 1
            same = same + 1 if move == previous else 1
            previous = move
            longest = max(longest, same)
            trace = row["before"]
            if trace.get("prediction", "none") != "none":
                counts[trace["prediction"]] += 1
            if trace.get("expected") == "exit":
                counts["exit_attempts"] += 1
                if row["after"] == "exit":
                    counts["hit_exit"] += 1
            if trace["policy"] == "recovery" and trace.get("remaining") == 0:
                counts["completed_recoveries"] += 1
            if trace["policy"] == "forecast" and trace["top"][0]["toward_exit"]:
                counts["coarse_exit_moves"] += 1
    return dict(events=dict(counts), changed_actions=changed, first_change=first_change,
                longest_same_action=longest)


def fidelity(path, demo):
    """Replay at the original seed is a calibration, never an evaluation win."""
    compared = equal = 0
    for (_, (frame, _), _, _), (_, (ref, _), _, _) in zip(
            stream.packets(path), stream.packets(demo)):
        compared += 1
        equal += int(np.array_equal(frame, ref))
    return dict(compared_frames=compared, identical_rgb=equal)


def trial(engine, root, arm, model, tape, group, seed, prefix, cap, deadline):
    if shutil.disk_usage(root).free < 2 * 1024**3:
        raise RuntimeError("Insufficient space for the next trial")
    mode = "repeat" if arm in ("playback", "fixed") else "model"
    repeat = tape if mode == "repeat" else None
    path = root / "tests" / f"{group}-{seed}-{arm}.av.gz"
    entry = experiment.capture(engine, path, seed, cap, mode, model,
                               dict(vision="grid", audio=True, slow=True),
                               deadline=deadline, repeat=repeat, prefix=prefix)
    checked = experiment.audit(path, model, repeat=repeat)
    if checked != entry["steps"] or stream.digest(path) != entry["recording_sha256"]:
        raise RuntimeError("Trial verification failed")
    entry.update(group=group, arm=arm, forced=len(prefix), audited=checked,
                 **diagnostics(path, tape, len(prefix)))
    print(group, seed, arm, entry["status"], entry["steps"], flush=True)
    return path, entry


def study(engine, root, source, deadline):
    start = time.monotonic()
    root.mkdir(parents=True, exist_ok=False)
    demo = demo140.prepare_demo(source, root / "demo", engine.wad_sha256)
    meta = stream.header(demo)
    recorded_seed = meta["seed"]
    if (meta.get("skill", 1) != 1 or meta["version"] != VERSION or
            type(recorded_seed) is not int or not 0 <= recorded_seed < 2_000_000_000
            or 14900000 <= recorded_seed <= 14900019 or
            recorded_seed in {seed for _, seed, _ in TRIALS}):
        raise ValueError("Expected the matching skill 1 demo with a separate training seed")
    old, new, training = train(engine, root, demo, deadline)
    tape = new.route.moves
    info = experiment.source_id()
    summary = dict(revision=info["revision"], python=info["python"], numpy=info["numpy"],
                   vizdoom=engine.version, map="E1M1", skill=1, tics=4, cap=CAP,
                   demo_steps=len(tape), training=training, trials=[], complete=False)

    def save():
        summary["elapsed_seconds"] = int(time.monotonic() - start)
        stream.save(root / "summary.json", summary)

    save()
    (root / "tests").mkdir()
    path, check = trial(engine, root, "playback", None, tape, "calibration",
                        recorded_seed, (), len(tape), deadline)
    summary["calibration"] = dict(check, **fidelity(path, demo))
    save()
    for group, seed, prefix in TRIALS:
        for arm, model in (("140", new), ("139", old), ("playback", None)):
            _, entry = trial(engine, root, arm, model, tape, group, seed, prefix, CAP, deadline)
            summary["trials"].append(entry)
            save()
    if stream.digest(root / "model.json") != training["model_sha256"]:
        raise RuntimeError("Evaluation checkpoint changed")
    summary["complete"] = True
    save()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iwad", required=True, type=Path)
    parser.add_argument("--demo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seconds", type=int, default=1200)
    args = parser.parse_args()
    os.umask(0o077)
    deadline = time.monotonic() + args.seconds
    with Engine(args.iwad, skill=1) as engine:
        study(engine, args.out, args.demo, deadline)


if __name__ == "__main__":
    main()
