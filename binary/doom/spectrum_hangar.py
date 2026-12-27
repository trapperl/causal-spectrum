"""Train and test one exact action quotient on matched, real E1M1 starts."""

import argparse
from collections import Counter
from pathlib import Path
import time

from . import record, stream
from .arena145 import Arena, SKILL, CHAMPION, LIMIT
from .engine import VERSION
from .spectrum_policy import ACTIONS, FORK, INDEX, MODES, cues, fit

SPLITS = {"first": range(15810001, 15810097), "second": range(15810097, 15810193),
          "calibration": range(15820001, 15820129), "test": range(15830001, 15830129)}


def menu(path):
    data = stream.load(path)
    if (type(data) is not list or len(data) != CHAMPION
            or any(type(v) is not list or not all(type(k) is str for k in v)
                   or len(set(v)) != len(v) for v in data)):
        raise ValueError("Expected the private second-leg 538-decision champion")
    plan = tuple(tuple(sorted(v)) for v in data)+((),)*(LIMIT-CHAMPION)
    old = plan[FORK]
    base = set(old) - {"MOVE_LEFT", "MOVE_RIGHT"}
    options = [old]
    for side in ("MOVE_LEFT", "MOVE_RIGHT", None):
        move = tuple(sorted(base | ({side} if side else set())))
        if move not in options:
            options.append(move)
    patches = tuple((move,) for move in options[:len(ACTIONS)])
    plans = tuple(plan[:FORK]+p+plan[FORK+1:] for p in patches)
    return patches, plans


def matched(seed, results):
    """Do not label a pre-fork ending as evidence about an unexecuted button."""
    if any(r.seed != seed for r in results):
        raise RuntimeError("Reordered starts")
    if results[0].steps <= FORK:
        if len({r.digest for r in results}) != 1 or any(r.choices for r in results):
            raise RuntimeError("Divergence before an unreachable decision")
        return None
    if (any(r.steps <= FORK or len(r.prefixes) <= INDEX for r in results)
            or len({r.prefixes[INDEX] for r in results}) != 1):
        raise RuntimeError("Actions lack a common pre-action prefix")
    return cues(results[0].trail[:INDEX+1])


def trials(arena, plans, seeds, policy=None):
    arms = [(p, None) for p in plans]
    if policy is not None:
        arms.append((plans[0], policy))
    jobs = [(s, p, True, player) for s in seeds for p, player in arms]
    results = arena.play(jobs)
    if len(results) != len(jobs):
        raise RuntimeError("Incomplete matched set")
    for i, seed in enumerate(seeds):
        group = results[i*len(arms):(i+1)*len(arms)]
        x = matched(seed, group)
        yield seed, x, tuple(int(group[a].by538) for a in ACTIONS), group


def evaluate(arena, plans, players):
    records = []
    reasons = {mode: Counter() for mode in players}
    for seed, x, ys, group in trials(arena, plans, SPLITS["test"], players["grouped"]):
        chosen = {"champion": 0}
        for mode, player in players.items():
            a, why = player.explain(x) if x is not None else (0, "not_reached")
            chosen[mode] = a
            reasons[mode][why] += 1
        actual = chosen["grouped"]
        live = group[-1]
        if (live.choices != (((FORK, actual),) if actual else ())
                or live.digest != group[actual].digest or live.by538 != group[actual].by538):
            raise RuntimeError("Frozen live policy disagrees with matched option")
        records.append(dict(seed=seed, cues=x, by538=ys, decisions=chosen,
                            status=[(r.status, r.steps) for r in group], live=live.digest))
    scores = {}
    for name in ("champion", *players):
        result = dict(exits=0, corrections=0, grouped_changed=0,
                      grouped_gained=0, grouped_lost=0)
        for r in records:
            ys = r["by538"]
            a, b = r["decisions"][name], r["decisions"]["grouped"]
            result["exits"] += ys[a]
            result["corrections"] += int(a != 0)
            result["grouped_changed"] += int(a != b)
            result["grouped_gained"] += int(ys[b] > ys[a])
            result["grouped_lost"] += int(ys[b] < ys[a])
        scores[name] = result
    return dict(starts=len(records), scores=scores, reasons=reasons,
                class_sharing_changed_play=bool(scores["raw"]["grouped_changed"])), records


def study(iwad, path, out, workers, seconds):
    if not 1 <= workers <= 8 or seconds <= 0:
        raise ValueError("Use 1 to 8 workers and a positive time limit")
    name, _ = record.identify(iwad)
    if name != "Doom shareware 1.9":
        raise ValueError("Use the champion's original Doom shareware 1.9 IWAD")
    patches, plans = menu(path)
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(complete=False, game=name, map="E1M1", skill=SKILL, primary=CHAMPION,
                   fork=FORK, vizdoom=VERSION, seeds={k: [v.start, v.stop-1]
                                                    for k, v in SPLITS.items()})
    stream.save(out/"summary.json", summary)
    with Arena(iwad, workers, time.monotonic()+seconds, skill=SKILL) as arena:
        rows = {}
        for split in ("first", "second", "calibration"):
            rows[split] = [(x, ys) for _, x, ys, _ in trials(arena, plans, SPLITS[split])
                           if x is not None]
            print(split, len(rows[split]), "reached fork", flush=True)
        players, audits = {}, {}
        for mode in MODES:
            players[mode], audits[mode] = fit(**rows, patches=patches, mode=mode)
        stream.save(out/"fit.json", dict(rows=rows, audits=audits, patches=patches,
                                        plan_sha256=stream.digest(path)))
        report, records = evaluate(arena, plans, players)
        stream.save(out/"audit.json", records)
        summary.update(complete=True, games=arena.games, test=report,
                       reached={k: len(v) for k, v in rows.items()},
                       quotient=audits["grouped"]["full"],
                       split_witnesses=len(audits["grouped"]["split"]),
                       past_witnesses=len(audits["grouped"]["past"]))
        stream.save(out/"summary.json", summary)
        print(stream.encode(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iwad", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--seconds", default=7200, type=int)
    args = parser.parse_args()
    study(args.iwad, args.plan, args.out, args.workers, args.seconds)


if __name__ == "__main__":
    main()
