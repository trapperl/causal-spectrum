"""Learn to correct the 544-button Hangar champion on fresh audiovisual evidence."""

import argparse
from collections import Counter
from pathlib import Path
import os
import time

from . import experiment, practice144 as practice, record, stream
from .arena144 import Arena, CHAMPION, STRIDE, LIMIT
from .engine import Engine, VERSION
from .reflex144 import Reflex, pad, paired


SMOKE = 15400001
FINAL = range(15510001, 15510501)
# First forty published outcomes from the separate parallel self-play run.
# Used only to identify the private route and engine, never to choose edits.
IDENTITY = "1100101110111110111101111111010001011101"
OLD_FIRST = 15300001


def load_plan(path):
    rows = stream.load(path)
    if (type(rows) is not list or len(rows) != CHAMPION or
            any(type(move) is not list or not all(type(b) is str for b in move)
                or len(move) != len(set(move)) for move in rows)):
        raise ValueError("Expected the private champion's 544 button lists")
    return tuple(tuple(sorted(move)) for move in rows)


def verify(arena, plan):
    rows = practice.baseline(arena, plan, range(OLD_FIRST, OLD_FIRST+len(IDENTITY)))
    if "".join(str(int(r.by544)) for r in rows) != IDENTITY:
        raise RuntimeError("Champion does not reproduce published 544-decision outcomes")
    return dict(games=len(rows), wins=sum(r.by544 for r in rows))


def frozen(path, model, digest):
    if (stream.digest(path) != digest or
            stream.encode(model.to_dict()) != stream.encode(stream.load(path)["model"])):
        raise RuntimeError("Scoring changed the frozen model")


def audit(policy, base, live):
    """Reproduce the choice using only the baseline prefix, before any change."""
    if live.seed != base.seed:
        raise RuntimeError("Scored starts are out of order")
    for index in range(len(base.trail)):
        at = index*STRIDE
        before = base.trail[:index+1]
        selected = policy.choose(before, at)
        if selected is None:
            continue
        if selected[0] != live.choice or not paired(base, live, at):
            raise RuntimeError("Cannot reproduce the sensory decision")
        return policy.inspect(before, at)
    if live.choice != -1 or live.digest != base.digest:
        raise RuntimeError("Unexpected departure from champion")
    return None


def drift_report(policy, bases):
    """Evaluate warning signals against the unchanged route after scoring."""
    report = {}
    for at in practice.FORKS:
        if at == CHAMPION:
            continue
        counts = Counter()
        for ref in bases:
            if ref.steps <= at:
                continue
            state = policy.chart.assess(ref.trail[:at//STRIDE+1])
            miss = not ref.by544
            alert = state["risk"] >= 70
            counts["seen"] += 1
            counts["misses"] += int(miss)
            counts["alerts"] += int(alert)
            counts["alerted_misses"] += int(alert and miss)
            counts["uncertain"] += int(state["uncertain"])
            counts["off_by_two_or_more"] += int(abs(state["lag"]) >= 2)
        report[str(at)] = dict(counts)
    return report


def evaluate(arena, policy, fixed, root, summary):
    games = [(s, p, True, agent) for s in FINAL for p, agent in
             ((pad(policy.champion), None), (fixed, None), (pad(policy.champion), policy))]
    results = arena.play(games)
    base, control, live = (results[i::3] for i in range(3))
    if [r.seed for r in base] != list(FINAL) or len(results) != len(games):
        raise RuntimeError("Incomplete final set")
    interventions, rows, private = Counter(), [], []
    for b, f, a in zip(base, control, live, strict=True):
        vote = audit(policy, b, a)
        if vote is not None:
            interventions[str(a.choice)] += 1
        rows.append([b.seed, b.status, b.steps, f.status, f.steps, a.status, a.steps, a.choice,
                     None if vote is None else vote["risk"]])
        private.append(dict(seed=b.seed, champion=b.digest, fixed=f.digest, player=a.digest,
                            choice=a.choice, vote=vote, trail=a.trail))
    stream.save(root / "audit.json", private)
    comparison = practice.compare(base, live)
    summary["test"] = dict(champion_vs_144=comparison, fixed_vs_144=practice.compare(control, live),
                           champion_vs_fixed=practice.compare(base, control),
                           exits_after_544=sum(r.status == "exit" and not r.by544 for r in live),
                           choices=dict(interventions), audited_choices=len(rows),
                           drift=drift_report(policy, base),
                           decisions=sum(r.steps for r in results),
                           fields=["seed", "champion", "steps", "fixed", "fixed_steps",
                                   "player", "player_steps", "fork_index", "risk"],
                           rows=rows)
    # Fixed predeclared subset, never selected based on winning or losing.
    again = arena.play(games[:36])
    if len(again) != min(36, len(games)) or any(r != s for r, s in zip(again, results)):
        raise RuntimeError("Repeated scoring games differ")
    summary["test"]["reproduced_games"] = len(again)


def study(iwad, path, root, workers, seconds):
    began = time.monotonic()
    root.mkdir(parents=True, exist_ok=False)
    game, wad = record.identify(iwad)
    if game != "Doom shareware 1.9":
        raise ValueError("Use the same Doom shareware 1.9 IWAD as the champion")
    champion = load_plan(path)
    src = experiment.source_id()
    summary = dict(complete=False, revision=src["revision"], python=src["python"], numpy=src["numpy"],
                   game=game, skill=1, map="E1M1", vizdoom=VERSION, tics=4, stride=STRIDE,
                   workers=workers, primary=CHAMPION, extended=LIMIT,
                   training=dict(map_first=practice.MAP_FIRST, check_first=practice.CHECK_FIRST,
                                 check_size=practice.CHECK, lessons_first=practice.LESSONS.start,
                                 tune_first=practice.TUNE.start, tune_size=len(practice.TUNE),
                                 lesson_size=len(practice.LESSONS), forks=practice.FORKS,
                                 children=practice.CHILDREN), rounds=[])
    with Engine(iwad, skill=1) as engine:
        summary["smoke"] = experiment.smoke(engine, SMOKE)
        if engine.wad_sha256 != wad or not summary["smoke"]["identical"]:
            raise RuntimeError("Preflight failed to reproduce sensors or game")
    with Arena(iwad, workers, began+seconds) as arena:
        def save(stage):
            summary.update(stage=stage, elapsed_seconds=int(time.monotonic()-began),
                           games=arena.games)
            stream.save(root / "summary.json", summary)
            print(stage, arena.games, "games", summary["elapsed_seconds"], "seconds", flush=True)

        save("preflight")
        summary["identity"] = verify(arena, champion)
        save("champion verified")
        policy, fixed = practice.train(arena, champion, root, summary, save)
        checkpoint = root / "model.json"
        stream.save(checkpoint, dict(model=policy.to_dict(), wad_sha256=wad, fixed=fixed))
        summary["model_sha256"] = digest = stream.digest(checkpoint)
        data = stream.load(checkpoint)
        loaded = Reflex.from_dict(data["model"])
        if (stream.encode(policy.to_dict()) != stream.encode(loaded.to_dict()) or
                loaded.champion != champion or pad(data["fixed"]) != fixed):
            raise RuntimeError("Checkpoint round-trip failed")
        save("frozen")
        evaluate(arena, loaded, fixed, root, summary)
        frozen(checkpoint, loaded, digest)
        summary["complete"] = True
        save("verified")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iwad", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=22, choices=range(1, 25))
    parser.add_argument("--seconds", type=int, default=1550)
    args = parser.parse_args()
    os.umask(0o077)
    study(args.iwad, args.plan, args.out, args.workers, args.seconds)


if __name__ == "__main__":
    main()
