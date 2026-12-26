"""Bounded Hangar study with disjoint paired practice, autonomous play and tests."""

import argparse
from collections import Counter
import os
from pathlib import Path
import time

from . import demo140, experiment, practice141, stream, study140
from .engine import Engine, VERSION
from .experience import Experience, HORIZON
from .model import LEFT, RIGHT


# Keep the two historical failures distinct from fresh, normal starts.
PRACTICE = tuple((14700001+i, 14710001+i) for i in range(16))
TRIALS = (tuple(("fresh", 14720001+i, ()) for i in range(16)) +
          (("previous", 14500001, ()), ("previous", 14500002, ()),
           ("turned", 14720001, (LEFT,)), ("turned", 14720002, (RIGHT,))))


def save_model(path, model, baseline):
    doc = stream.load(baseline)
    stream.save(path, dict(doc, model=model.to_dict()))
    loaded = experiment.load_checkpoint(path, doc["wad_sha256"])
    if stream.encode(loaded.to_dict()) != stream.encode(model.to_dict()):
        raise RuntimeError("Lesson checkpoint changed during reload")
    return loaded


def learn(engine, root, demo, summary, save, deadline, *, archive=None):
    # Train a matched 140 checkpoint on the one demo and its practice data.
    folder = root / "control"
    _, control, training = study140.train(engine, folder, demo, deadline)
    summary["training"] = training
    save()
    baseline = folder / "model.json"
    player = experiment.load_checkpoint(baseline, engine.wad_sha256)
    player.lessons = Experience()
    path = root / "model.json"
    for pair_seed, play_seed in PRACTICE:
        pairs = practice141.compare(engine, player, pair_seed, deadline, archive=archive)
        game = practice141.play_and_learn(engine, player, play_seed, deadline, archive=archive)
        player = save_model(path, player, baseline)
        summary["practice"].append(dict(comparison=pairs, game=game))
        save()
        print("Practice", pair_seed, pairs["pairs"], "pairs", play_seed, game["status"],
              game["steps"], flush=True)
    matched = sum(row["comparison"]["pairs"] for row in summary["practice"])
    if not matched:
        raise RuntimeError("No verified intervention comparisons")
    summary["experience"] = dict(pairs=matched, decisions_to_death=HORIZON,
                                 risk_cells=len(player.lessons.risks),
                                 danger_labels=sum(n for n, _ in player.lessons.risks.values()),
                                 recovery_examples=len(player.lessons.wins),
                                 episodes=player.lessons.episodes)
    summary["model_sha256"] = stream.digest(path)
    summary["control_sha256"] = stream.digest(baseline)
    save()
    return player, control


def verify_frozen(root, player, control, summary):
    for agent, file, key in ((player, root / "model.json", "model_sha256"),
                             (control, root / "control" / "model.json", "control_sha256")):
        if (stream.digest(file) != summary[key] or
                stream.encode(agent.to_dict()) != stream.encode(stream.load(file)["model"])):
            raise RuntimeError("A frozen model changed")


def evaluate(engine, root, player, control, summary, save, deadline):
    tape = control.route.moves
    verify_frozen(root, player, control, summary)
    for group, seed, prefix in TRIALS:
        for arm, agent in (("141", player), ("140", control), ("playback", None)):
            _, entry = study140.trial(engine, root, arm, agent, tape, group, seed,
                                      prefix, study140.CAP, deadline)
            summary["trials"].append(entry)
            save()
    verify_frozen(root, player, control, summary)
    summary["exits"] = {
        group: dict(Counter(row["arm"] for row in summary["trials"]
                            if row["group"] == group and row["status"] == "exit"))
        for group in sorted({g for g, _, _ in TRIALS})}


def calibrate(iwad, root, demo, seed, player, deadline, *, name="141"):
    """Use new engines with recorder initialization for in-sample checks only."""
    arm = "playback" if player is None else name
    tape = tuple(action for _, _, action, _ in stream.packets(demo))
    with Engine(iwad, skill=1, initial_seed=seed) as engine:
        path, row = study140.trial(engine, root, arm, player, tape, "calibration",
                                   seed, (), len(tape), deadline)
    return dict(row, **study140.fidelity(path, demo))


def study(iwad, root, source, deadline):
    start = time.monotonic()
    root.mkdir(parents=True, exist_ok=False)
    (root / "tests").mkdir()
    from .record import identify
    name, wad = identify(iwad)
    if not name:
        raise ValueError("Expected an original Doom 1 release")
    demo = demo140.prepare_demo(source, root / "demo", wad)
    meta = stream.header(demo)
    seed = meta.get("seed")
    used = ({n for pair in PRACTICE for n in pair} | {n for _, n, _ in TRIALS} |
            set(range(study140.TRAIN, study140.TRAIN+4097)) | {study140.TRAIN+100000})
    if (meta.get("skill", 1) != 1 or meta["version"] != VERSION or
            type(seed) is not int or not 0 <= seed < 2_000_000_000 or seed in used
            or 14900000 <= seed <= 14900019):
        raise ValueError("Expected a matching skill 1 demo with a distinct seed")
    info = experiment.source_id()
    summary = dict(revision=info["revision"], python=info["python"], numpy=info["numpy"],
                   vizdoom=VERSION, game=name, map="E1M1", skill=1, tics=4, cap=study140.CAP,
                   demo_steps=demo140.DECISIONS, calibration={}, practice=[], trials=[],
                   complete=False)

    def save():
        summary["elapsed_seconds"] = int(time.monotonic() - start)
        stream.save(root / "summary.json", summary)

    check = calibrate(iwad, root, demo, seed, None, deadline)
    summary["calibration"]["playback"] = check
    save()
    # The two calibration games are from training conditions. Keep them
    # separate even on a perfect exit. Report any fidelity loss explicitly.
    with Engine(iwad, skill=1) as engine:
        player, control = learn(engine, root, demo, summary, save, deadline)
    summary["calibration"]["141"] = calibrate(iwad, root, demo, seed, player, deadline)
    save()
    with Engine(iwad, skill=1) as engine:
        evaluate(engine, root, player, control, summary, save, deadline)
    summary["complete"] = True
    save()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iwad", required=True, type=Path)
    parser.add_argument("--demo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seconds", type=int, default=1300)
    args = parser.parse_args()
    os.umask(0o077)
    study(args.iwad, args.out, args.demo, time.monotonic()+args.seconds)


if __name__ == "__main__":
    main()
