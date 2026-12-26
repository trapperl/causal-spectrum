"""A frozen 142 control and an evidence-gated navigator on fresh Hangar starts."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

from . import demo140, experiment, map_viewer, record, stream, study140, study141, study142
from .engine import Engine, VERSION
from .guide143 import Guide
from .model import LEFT, RIGHT


PAIR_SEEDS = tuple(range(15010001, 15010025))
# Use previous playback wins ONLY as explicit retention/perturbation checks.
KNOWN = (14820005, 14820006, 14820009, 14820014, 14820015)
TRIALS = (tuple(("fresh", s, ()) for s in range(15020001, 15020025)) +
          tuple(("retention", s, ()) for s in KNOWN) +
          (("turned", KNOWN[0], (LEFT,)), ("turned", KNOWN[1], (RIGHT,))))


def fit(engine, root, demo, summary, save, deadline):
    folder = root / "baseline"
    folder.mkdir()
    control, _ = study142.fit(engine, folder, demo, summary["base"], save, deadline)
    source = folder / "model.json"
    summary["control_sha256"] = stream.digest(source)
    player = experiment.load_checkpoint(source, engine.wad_sha256)
    guide = player.guide = Guide.fit(demo, player)
    for seed in PAIR_SEEDS:
        pair = guide.calibrate(engine, player, seed, deadline)
        summary["pairs"].append(pair)
        save()
        print("Training comparison", seed, pair["baseline"], pair["variant"], flush=True)
    if guide.fork is not None and not len(guide.gate):
        raise RuntimeError("No matching pre-action histories for the proposed change")
    summary["training"] = dict(reference_regions=len(guide.kinds),
                               kinds=dict(Counter(guide.kinds)), fork_index=guide.fork,
                               pairs=len(guide.gate), saved_paths=len(player.atlas.paths))
    path = root / "model.json"
    player = study141.save_model(path, player, source)
    summary["model_sha256"] = stream.digest(path)
    save()
    return player, control


def frozen(root, player, control, summary):
    for model, path, key in ((player, root / "model.json", "model_sha256"),
                             (control, root / "baseline/model.json", "control_sha256")):
        if (stream.digest(path) != summary[key] or
                stream.encode(model.to_dict()) != stream.encode(stream.load(path)["model"])):
            raise RuntimeError("Frozen model changed")


def read_map(path):
    events = []
    navigation, types, choices = Counter(), {}, Counter()
    changed, clear, ambiguous, peak, changes = 0, 0, 0, 0, Counter()
    with path.with_suffix(".jsonl").open(encoding="utf-8") as log:
        for line in log:
            trace = json.loads(line)["before"]
            event = trace["spatial"]
            if event["step"] != len(events)+1:
                raise RuntimeError("Incomplete region history")
            event.update(possible=len(trace.get("hypotheses", ())),
                         confident=trace.get("confident", False),
                         changed=trace.get("changed_by_map", False))
            events.append(event)
            types[event["node"]] = event["kind"]
            if trace.get("navigation"):
                navigation[trace["navigation"]] += 1
            if trace.get("changed_by_map"):
                changes[trace["navigation"]] += 1
                changed += 1
            if trace.get("gate"):
                choices[trace["gate"]["reason"]] += 1
            clear += int(trace.get("confident", False))
            ambiguous += int(len(trace.get("hypotheses", ())) > 1)
            peak = max(peak, trace.get("search_steps", 0))
    metrics = dict(regions=len(types), kinds=dict(Counter(types.values())),
                   revisits=sum(e["loop"] for e in events), plans=events[-1]["searches"],
                   navigation=dict(navigation), changed_by_map=changed,
                   changes=dict(changes), confident=clear, ambiguous=ambiguous,
                   longest_search=peak, choices=dict(choices))
    return events, metrics


def evaluate(engine, root, player, control, summary, save, deadline):
    frozen(root, player, control, summary)
    tape = control.route.moves
    best = -1
    for group, seed, prefix in TRIALS:
        for arm, agent in (("143", player), ("142", control), ("playback", None)):
            path, row = study140.trial(engine, root, arm, agent, tape, group, seed, prefix,
                                       study140.CAP, deadline)
            if arm == "143":
                events, row["map"] = read_map(path)
                page = map_viewer.render(events, title=f"Hangar · {group} {seed}",
                                         outcome=row["status"])
                path.with_suffix(".html").write_text(page, encoding="utf-8")
                # First fresh changed win, then unchanged win, then first failure.
                rank = (1+int(row["changed_actions"] > 0)) if row["status"] == "exit" else 0
                if group == "fresh" and rank > best:
                    best = rank
                    illustration = study142.picture(events, row)
                    details = ("kind", "possible", "confident", "changed")
                    illustration["fields"] = list(illustration["fields"]) + list(details)
                    for point, event in zip(illustration["points"], events, strict=True):
                        point.extend(event[field] for field in details)
                    stream.save(root / "map.json", illustration)
                    summary["illustration_seed"] = seed
            summary["trials"].append(row)
            save()
    frozen(root, player, control, summary)
    for group in sorted({g for g, _, _ in TRIALS}):
        rows = {(r["arm"], r["seed"]): r for r in summary["trials"] if r["group"] == group}
        pairs = Counter()
        for g, seed, _ in TRIALS:
            if g != group:
                continue
            new, fixed = rows["143", seed], rows["playback", seed]
            a, b = new["status"] == "exit", fixed["status"] == "exit"
            pairs["both" if a and b else "gained" if a else "lost" if b else "neither"] += 1
            pairs["unchanged_exits"] += int(a and not new["changed_actions"])
        summary["paired_results"][group] = dict(pairs)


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
    used = ({s for pair in study141.PRACTICE for s in pair} | set(study142.ADAPT) |
            set(PAIR_SEEDS) | {s for _, s, _ in TRIALS + study142.TRIALS + study141.TRIALS} |
            set(range(study140.TRAIN, study140.TRAIN+4097)) | {study140.TRAIN+100000})
    if (meta.get("skill", 1) != 1 or meta["version"] != VERSION or
            type(seed) is not int or not 0 <= seed < 2_000_000_000 or seed in used
            or 14900000 <= seed <= 14900019):
        raise ValueError("Select the matching skill 1 demonstration with a separate seed")
    src = experiment.source_id()
    summary = dict(revision=src["revision"], python=src["python"], numpy=src["numpy"],
                   vizdoom=VERSION, game=name, map="E1M1", skill=1, tics=4, cap=study140.CAP,
                   demo_steps=demo140.DECISIONS, base=dict(practice=[], adaptation=[]),
                   calibration={}, pairs=[], trials=[], paired_results={}, complete=False)

    def save():
        summary["elapsed_seconds"] = int(time.monotonic() - start)
        stream.save(root / "summary.json", summary)

    summary["calibration"]["playback"] = study141.calibrate(iwad, root, demo, seed, None, deadline)
    save()
    with Engine(iwad, skill=1) as engine:
        player, control = fit(engine, root, demo, summary, save, deadline)
    summary["calibration"]["143"] = study141.calibrate(iwad, root, demo, seed, player,
                                                       deadline, name="143")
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
