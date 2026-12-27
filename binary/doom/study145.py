"""One integer consequence learner. Harder Hangar, skill retention and a cart."""

import argparse
from collections import Counter
import os
from pathlib import Path
import time

from binary import abstraction145, transfer145
from . import experiment, forecast145, practice145 as practice, record, stream
from .arena145 import Arena, OFFSETS, SKILL, CHAMPION, LIMIT
from .engine import Engine, VERSION
from .planner145 import Planner


SMOKE = 15600001
OLD = tuple(range(15310001, 15310017)) + (15310051, 15310115)
REFERENCE = range(15601001, 15601033)
RETURN = range(15720001, 15720101)


def load_plan(path):
    data = stream.load(path)
    if (type(data) is not list or len(data) != CHAMPION
            or any(type(v) is not list or not all(type(k) is str for k in v)
                   or len(set(v)) != len(v) for v in data)):
        raise ValueError("Expected the private second-leg 538-decision champion")
    return tuple(tuple(sorted(v)) for v in data)+((),)*(LIMIT-CHAMPION)


def action_audit(player, live, control):
    """Replay each decision from its own sampled pre-action trace."""
    choices = ()
    votes = flips = 0
    for i, _ in enumerate(live.trail):
        at = OFFSETS[i]
        info = player.explain(live.trail[:i+1], at, choices)
        if info:
            votes += int(info["map_vote"] != 0)
            flips += int(info["take"] != info["would_without_map"])
            if info["take"]:
                if not choices and live.prefixes[i:i+1] != control.prefixes[i:i+1]:
                    raise RuntimeError("First choice does not share champion prefix")
                choices += ((at, at+1),)
    if choices != live.choices or (not choices and live.digest != control.digest):
        raise RuntimeError("Cannot reproduce the observed choices")
    return votes, flips


def evaluate(arena, policy, fixed, root):
    one = Planner(policy.plan, policy.places, policy.patches, policy.first)
    blind_map = Planner(policy.plan, policy.places, policy.patches,
                        policy.first, policy.second, use_map=False)
    policies = (None, None, one, blind_map, policy)
    jobs = [(seed, fixed if j == 1 else policy.plan, True, p)
            for seed in practice.FINAL for j, p in enumerate(policies)]
    results = arena.play(jobs)
    arms = [results[i::5] for i in range(5)]
    if len(results) != len(jobs) or [r.seed for r in arms[0]] != list(practice.FINAL):
        raise RuntimeError("Incomplete test set")
    rows, private, counts, first, second = [], [], Counter(), Counter(), Counter()
    votes = flips = 0
    for group in zip(*arms, strict=True):
        base, _, single, _, multi = group
        for p, live in zip(policies[2:], group[2:], strict=True):
            v, f = action_audit(p, live, base)
            if p is policy:
                votes += v
                flips += f
        if single.choices != multi.choices[:1]:
            raise RuntimeError("First choice changed between policies")
        if len(multi.choices) < 2 and multi.digest != single.digest:
            raise RuntimeError("Unexplained difference before second correction")
        if len(multi.choices) == 2:
            i = OFFSETS.index(multi.choices[1][0])
            if single.prefixes[i:i+1] != multi.prefixes[i:i+1]:
                raise RuntimeError("Sensory prefix changed before second correction")
        counts[str(len(multi.choices))] += 1
        if multi.choices:
            first[str(multi.choices[0][0])] += 1
        if len(multi.choices) > 1:
            second[str(multi.choices[1][0])] += 1
        rows.append([base.seed, *[[r.status, r.steps] for r in group],
                     [k for k, _ in multi.choices]])
        private.append(dict(seed=multi.seed, trail=multi.trail,
                            digests=[r.digest for r in group], choices=multi.choices))
    stream.save(root / "audit.json", private)
    replay = arena.play(jobs[:50])
    if replay != results[:50]:
        raise RuntimeError("Scored replay mismatch")
    names = ["champion", "fixed", "single", "no_map", "multi"]
    comparisons = {name: practice.match(arm, arms[4]) for name, arm in zip(names[:4], arms[:4])}
    return dict(versus=comparisons, counts=dict(counts), first=dict(first), second=dict(second),
                map_votes=votes, map_choice_flips=flips, reproduced_games=len(replay),
                audited_policies=3*len(rows), decisions=sum(r.steps for r in results),
                fields=["seed", *names, "correction_offsets"], rows=rows)


def retention(arena, policy):
    jobs = [(s, policy.plan, True, p) for s in RETURN for p in (None, policy)]
    results = arena.play(jobs)
    if [r.seed for r in results[::2]] != list(RETURN):
        raise RuntimeError("Incomplete skill-one return")
    for a, b in zip(results[::2], results[1::2], strict=True):
        action_audit(policy, b, a)
    return practice.match(results[::2], results[1::2])


def study(iwad, path, root, workers, seconds):
    start = time.monotonic()
    deadline = start+seconds
    root.mkdir(parents=True, exist_ok=False)
    name, wad = record.identify(iwad)
    if name != "Doom shareware 1.9":
        raise ValueError("Expected the champion's stock Doom shareware 1.9")
    plan = load_plan(path)
    src = experiment.source_id()
    summary = dict(complete=False, revision=src["revision"], python=src["python"],
                   numpy=src["numpy"], vizdoom=VERSION, game=name, map="E1M1", skill=SKILL,
                   primary=CHAMPION, extended=LIMIT, workers=workers, tics=4,
                   seeds={k: [v.start, v.stop-1] for k, v in dict(
                       reference=REFERENCE, map=practice.MAP, screening=practice.SCREEN,
                       checks=practice.CHECK, fit=practice.FIT, second=practice.SECOND,
                       forecast=practice.AUDIT, test=practice.FINAL, retention=RETURN).items()})
    prior = 0
    def save(stage):
        summary.update(stage=stage, elapsed_seconds=int(time.monotonic()-start),
                       games=prior+arena.games)
        stream.save(root / "summary.json", summary)
        print(stage, summary["games"], "games", summary["elapsed_seconds"], "seconds", flush=True)

    with Engine(iwad, skill=SKILL) as engine:
        summary["smoke"] = experiment.smoke(engine, SMOKE)
        if engine.wad_sha256 != wad or not summary["smoke"]["identical"]:
            raise RuntimeError("Mismatched game or nonrepeatable sensors")
    summary["cart"] = transfer145.run()
    summary["abstraction"] = abstraction145.compare()
    with Arena(iwad, workers, deadline, skill=1) as arena:
        save("preflight")
        old = practice.baseline(arena, plan, OLD)
        if [r.by538 for r in old] != [True]*16+[False, False]:
            raise RuntimeError("Second champion did not reproduce published outcomes")
        summary["identity_checked"] = len(old)
        ref = practice.baseline(arena, plan, REFERENCE)
        references = [r.trail for r in ref if r.by538]
        if not references:
            raise RuntimeError("No fresh winning reference")
        save("champion verified")
    prior += arena.games

    with Arena(iwad, workers, deadline) as arena:
        player, fixed, training = practice.train(arena, plan, references, summary, save)
        checkpoint = root / "model.json"
        stream.save(checkpoint, dict(wad_sha256=wad, model=player.to_dict(), fixed=fixed))
        summary["model_sha256"] = digest = stream.digest(checkpoint)
        data = stream.load(checkpoint)
        loaded = Planner.from_dict(data["model"])
        if (stream.encode(loaded.to_dict()) != stream.encode(player.to_dict()) or
                tuple(map(tuple, data["fixed"])) != fixed or loaded.plan != plan):
            raise RuntimeError("Checkpoint reload changed policy")
        save("frozen")
        audit, _ = practice.matrix(arena, plan, loaded.patches, practice.AUDIT)
        summary["forecast"] = forecast145.score(training, audit)
        save("forecast audit")
        summary["test"] = evaluate(arena, loaded, fixed, root)
        save("harder test")
    prior += arena.games
    with Arena(iwad, workers, deadline, skill=1) as arena:
        summary["retention"] = retention(arena, loaded)
        if (stream.digest(checkpoint) != digest or
                stream.encode(loaded.to_dict()) != stream.encode(data["model"])):
            raise RuntimeError("Scoring altered frozen model")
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
