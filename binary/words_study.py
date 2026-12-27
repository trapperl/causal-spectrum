"""Train one word memory on two games and grade every sentence exactly."""

import argparse
from itertools import product
import json
from pathlib import Path
from random import Random
import time

import lessons
from words import Words


# Two disjoint sets of held-out combinations. The first was used while the
# learner was being built. The second was set aside for one final test.
FINAL = False


def held(f):
    """Combinations kept out of every lesson, chosen before training."""
    if f["game"] == "chess":
        pairs = {("knight", "bishop"), ("bishop", "queen"), ("rook", "pawn"), ("pawn", "rook"),
                 ("queen", "knight"), ("king", "rook")}
        if FINAL:
            return f.get("act") == "take" and (f["piece"], f["target"]) in pairs
        return (f.get("act") == "take" and
                (f["piece"], f["target"]) in {("knight", "queen"), ("bishop", "rook"), ("rook", "knight"),
                                              ("pawn", "bishop"), ("queen", "pawn"), ("king", "pawn")})
    if f["kind"] in ("doing", "next"):
        # Every fifth way of combining the buttons, spread evenly.
        i = 0
        for key, values in BUTTONS.items():
            i = 3*i + values.index(f[key])
        return i % 5 == (4 if FINAL else 2)
    return False


BUTTONS = dict(go=("", "forward", "back"), slide=("", "left", "right"),
               turn=("", "left", "right"), fire=("", "yes"), use=("", "yes"),
               fast=("", "yes"))


def combinations():
    """Everything the buttons could say. Sprinting needs forward motion."""
    for values in product(*BUTTONS.values()):
        f = dict(zip(BUTTONS, values))
        if not f["fast"] or f["go"] == "forward":
            for kind in ("doing", "next"):
                yield dict(game="doom", kind=kind, **f)


def knight_scale(path):
    """Its own idea of a knight, from its learned values on a central square."""
    v = {k: int(x) for k, x in (row.split() for row in path.read_text().splitlines())}
    return max(1, v["knight"] + 3*v["knight_forward"] + 4*v["knight_center"] + 6*v["knight_reach"])


def moments(doom, chess, scale):
    rows = {"train": [], "test": []}
    for name, files in (("doom", doom), ("chess", chess)):
        n = 0
        for path in files:
            for line in path.read_text().splitlines():
                game, n = json.loads(line), n+1
                part = "test" if n % 5 == 0 else "train"   # whole games
                for row in game["rows"] if name == "doom" else game["plies"]:
                    rows[part] += lessons.doom(row) if name == "doom" else lessons.chess(row, scale)
    return rows


def grade(model, tests):
    ok = {}
    for f in tests:
        key = f["game"], f["kind"], "new" if held(f) else "heard"
        row = ok.setdefault(key, [0, 0])
        row[0] += model.say(f) in lessons.phrases(f)
        row[1] += 1
    return {" ".join(k): v for k, v in sorted(ok.items())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--doom", type=Path, nargs="+", required=True)
    p.add_argument("--chess", type=Path, nargs="+", required=True)
    p.add_argument("--player", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lessons", type=int, nargs="+", default=[300, 1000, 3000, 10000, 30000])
    p.add_argument("--final", action="store_true", help="the untouched held-out set")
    a = p.parse_args()
    global FINAL
    FINAL = a.final
    rng = Random(145)
    rows = moments(a.doom, a.chess, knight_scale(a.player))
    groups = {}
    for f in rows["train"]:
        if not held(f):
            groups.setdefault((f["game"], f["kind"]), []).append(f)
    # Babbling: half of the Doom motion lessons use random buttons.
    babble = [f for f in combinations() if not held(f)]
    for kind in ("doing", "next"):
        real, free = groups["doom", kind], [f for f in babble if f["kind"] == kind]
        groups["doom", kind] = [rng.choice(real if i % 2 else free) for i in range(len(real))]
    # Hear every kind of thought equally often.
    feed = [rng.choice(groups[k]) for _ in range(max(a.lessons)//len(groups)+1) for k in sorted(groups)]
    pairs = [(f, rng.choice(sorted(lessons.phrases(f)))) for f in feed[:max(a.lessons)]]
    # Distinct test situations, so common moments cannot dominate the score.
    unique = {json.dumps(f, sort_keys=True): f for f in rows["test"]}
    unique.update((json.dumps(f, sort_keys=True), f) for f in combinations() if held(f))
    tests = [unique[k] for k in sorted(unique)]
    known = {json.dumps(f, sort_keys=True) for f, _ in pairs}
    report = dict(train_moments=len(rows["train"]), test_situations=len(tests),
                  never_met=sum(k not in known for k in unique), curve={})
    for n in a.lessons:
        start, model = time.time(), Words()
        for f, s in pairs[:n]:
            model.hear(f, s)
        model.learn()
        report["curve"][n] = g = grade(model, tests)
        total = [sum(v[i] for v in g.values()) for i in (0, 1)]
        new = [sum(v[i] for k, v in g.items() if k.endswith("new")) for i in (0, 1)]
        print(n, "lessons", "all", total, "held-out combinations", new, round(time.time()-start, 1), "s", flush=True)
    (a.out/"words.json").write_text(json.dumps(model.to_dict()))
    # Same sentences, facts dealt out to the wrong moments of the same kind.
    wrong = Words()
    decks = {}
    for f, _ in pairs:
        decks.setdefault((f["game"], f["kind"]), []).append(f)
    for d in decks.values():
        rng.shuffle(d)
    for f, s in pairs:
        wrong.hear(decks[f["game"], f["kind"]].pop(), s)
    wrong.learn()
    report["mismatched_facts"] = g = grade(wrong, tests)
    print("mismatched control", [sum(v[i] for v in g.values()) for i in (0, 1)])
    report["meanings"] = model.meanings()
    report["vocabulary"] = len({w for _, words in model.lessons for w in words})
    report["kinds"] = model.names
    (a.out/"report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["curve"][a.lessons[-1]]))
    print("kinds it found", {k: len(v) for k, v in model.names.items()}, "vocabulary", report["vocabulary"])
    bad = [f for f in tests if model.say(f) not in lessons.phrases(f)]
    for f in rng.sample(bad, min(8, len(bad))):
        print("MISS", {k: v for k, v in f.items() if v}, "->", model.say(f))
    m = report["meanings"]
    for w in "knight queen checkmate captures forward left sidestepping shooting switch trouble winning castle".split():
        print(w, m.get(w))


if __name__ == "__main__":
    main()
