"""Experiment 142. Learn a graph, keep winning paths, compare held-out exits."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

from . import demo140, experiment, map_viewer, practice141, record, stream, study140, study141
from .atlas import Atlas
from .engine import Engine, VERSION
from .features import Encoder
from .model import LEFT, RIGHT
from .navigation import descriptor


ADAPT = tuple(range(14810001, 14810009))
TRIALS = (tuple(("fresh", 14820001+i, ()) for i in range(16)) +
          (("loop", 14720007, ()), ("loop", 14500001, ()),
           ("turned", 14820001, (LEFT,)), ("turned", 14820002, (RIGHT,))))


def read_map(path):
    """Reduce a private trace to the player's estimates for one scored game."""
    events, switches = [], Counter()
    refused = 0
    with path.with_suffix(".jsonl").open(encoding="utf-8") as log:
        for line in log:
            trace = json.loads(line)["before"]
            event = trace["spatial"]
            if event["step"] != len(events)+1:
                raise RuntimeError("Incomplete map history")
            events.append(event)
            if trace.get("switch"):
                switches[trace["switch"]] += 1
            refused += int(trace.get("exit_rejected", False))
    last = events[-1]
    metrics = dict(places=last["known"], corrections=sum(e["loop"] for e in events),
                   escapes=sum(e["escape"] for e in events), splits=last["splits"],
                   plans=last["searches"], switches=dict(switches), exit_checks_refused=refused)
    return events, metrics


def picture(events, row):
    """Only estimated geometry and display categories. No gameplay input data."""
    fields = ("x", "y", "heading", "node", "loop", "escape", "goal", "known", "policy")
    return dict(seed=row["seed"], outcome=row["status"], fields=fields,
                points=[[event[f] for f in fields] for event in events])


def base_wins(root, atlas):
    # Include even an incidental training exit. Never read validation or test data.
    for file in sorted((root / "control" / "baseline" / "train").glob("*.av.gz")):
        encoder, previous, log = Encoder(), (), atlas.start()
        for _, (rgb, pcm), move, status in stream.packets(file):
            row = encoder.push(rgb, pcm, previous)
            log.append(rgb, descriptor(rgb), row[40:45], move)
            previous = move
        atlas.keep("base", stream.header(file)["seed"], log, status)


def fit(engine, root, demo, summary, save, deadline):
    atlas = Atlas()
    old_root = root / "shared"
    old_root.mkdir()
    # The collector observes the 141 run but cannot change its decisions.
    old, _ = study141.learn(engine, old_root, demo, summary, save, deadline, archive=atlas)
    base_wins(old_root, atlas)
    original = old_root / "model.json"
    summary["control141_sha256"] = stream.digest(original)
    player = experiment.load_checkpoint(original, engine.wad_sha256)
    player.atlas = atlas
    checkpoint = root / "model.json"
    player = study141.save_model(checkpoint, player, original)
    for seed in ADAPT:
        game = practice141.play_and_learn(engine, player, seed, deadline, archive=player.atlas)
        player = study141.save_model(checkpoint, player, original)
        summary["adaptation"].append(game)
        save()
        print("Map practice", seed, game["status"], game["steps"], flush=True)
    paths = player.atlas.paths
    summary["saved_wins"] = dict(Counter(p.kind for p in paths))
    summary["offers"] = [[index, score, wins, support] for index, (score, wins, support, _)
                         in sorted(player.atlas.offers().items())]
    expected = sum((d["comparison"]["control"] == "exit") +
                   d["comparison"]["variant_exits"] + (d["game"]["status"] == "exit")
                   for d in summary["practice"])
    expected += sum(g["status"] == "exit" for g in summary["adaptation"])
    if sum(p.kind != "base" for p in paths) != expected:
        raise RuntimeError("Lost a winning practice trajectory")
    summary["model_sha256"] = stream.digest(checkpoint)
    save()
    return player, old


def frozen(root, player, old, summary):
    for agent, path, key in ((player, root / "model.json", "model_sha256"),
                             (old, root / "shared/model.json", "control141_sha256")):
        if (stream.digest(path) != summary[key] or
                stream.encode(agent.to_dict()) != stream.encode(stream.load(path)["model"])):
            raise RuntimeError("A frozen policy changed")


def evaluate(engine, root, player, old, summary, save, deadline):
    frozen(root, player, old, summary)
    human = old.route.moves
    # Fixed control from the highest-ranked offer, selected before any test.
    offers = player.atlas.offers()
    winner = max(offers.values(), default=None)
    fixed = player.atlas.paths[winner[3][0]].route.moves if winner else human
    summary["fixed_is_human"] = fixed == human
    selected = None
    for group, seed, prefix in TRIALS:
        for arm, model in (("142", player), ("141", old), ("playback", None), ("fixed", None)):
            if arm == "fixed" and (fixed == human or group != "fresh"):
                continue
            path, row = study140.trial(engine, root, arm, model,
                                       fixed if arm == "fixed" else human, group, seed,
                                       prefix, study140.CAP, deadline)
            if arm == "142":
                events, row["map"] = read_map(path)
                row["changes_from_fixed"] = study140.diagnostics(path, fixed, len(prefix))["changed_actions"]
                title = f"Hangar · {group} {seed}"
                page = map_viewer.render(events, title=title, outcome=row["status"])
                path.with_suffix(".html").write_text(page, encoding="utf-8")
                # Illustrate the first fresh exit, or the first fresh attempt if
                # none exits. Never select or export the private human recording.
                if group == "fresh" and (selected is None or
                        (selected["outcome"] != "exit" and row["status"] == "exit")):
                    selected = picture(events, row)
                    stream.save(root / "map.json", selected)
                    summary["illustration_seed"] = seed
            summary["trials"].append(row)
            save()
    frozen(root, player, old, summary)
    summary["exits"] = {group: dict(Counter(r["arm"] for r in summary["trials"]
                                             if r["group"] == group and r["status"] == "exit"))
                        for group in sorted({g for g, _, _ in TRIALS})}


def study(iwad, root, source, deadline):
    start = time.monotonic()
    root.mkdir(parents=True, exist_ok=False)
    (root / "tests").mkdir()
    name, wad = record.identify(iwad)
    if not name:
        raise ValueError("Expected a verified original Doom IWAD")
    demo = demo140.prepare_demo(source, root / "demo", wad)
    meta = stream.header(demo)
    seed = meta.get("seed")
    used = ({s for pair in study141.PRACTICE for s in pair} | set(ADAPT) |
            {s for _, s, _ in TRIALS + study141.TRIALS} |
            set(range(study140.TRAIN, study140.TRAIN+4097)) | {study140.TRAIN+100000})
    if (meta.get("skill", 1) != 1 or meta["version"] != VERSION or
            type(seed) is not int or not 0 <= seed < 2_000_000_000 or seed in used
            or 14900000 <= seed <= 14900019):
        raise ValueError("Use the original skill 1 demonstration with its own seed")
    src = experiment.source_id()
    summary = dict(revision=src["revision"], python=src["python"], numpy=src["numpy"],
                   vizdoom=VERSION, game=name, map="E1M1", skill=1, tics=4, cap=study140.CAP,
                   demo_steps=demo140.DECISIONS, calibration={}, practice=[], adaptation=[],
                   trials=[], complete=False)

    def save():
        summary["elapsed_seconds"] = int(time.monotonic() - start)
        stream.save(root / "summary.json", summary)

    summary["calibration"]["playback"] = study141.calibrate(iwad, root, demo, seed, None, deadline)
    save()
    with Engine(iwad, skill=1) as engine:
        player, old = fit(engine, root, demo, summary, save, deadline)
    summary["calibration"]["142"] = study141.calibrate(iwad, root, demo, seed, player,
                                                       deadline, name="142")
    save()
    with Engine(iwad, skill=1) as engine:
        evaluate(engine, root, player, old, summary, save, deadline)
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
