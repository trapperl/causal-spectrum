"""Improve a button plan by counting exits over many simultaneous games.

Each round proposes changed plans, plays all of them on the same new practice
starts, drops the weaker ones and gives the survivors more new starts. The
current best plan plays every start too. Nothing here uses gradients or
floating-point scores: a plan is judged by wins and games, both integers.
"""

import argparse
import json
from pathlib import Path
from random import Random
import time

from .pool import Pool


PRACTICE = 15110000   # Selection starts, consumed in order and never reused.
STAGES = ((120, 16), (30, 40), (8, 100))   # plans kept, new games each
EXTRA = 400           # Head-to-head starts against the current best plan.


def _set(move, remove=(), add=()):
    return tuple(sorted((set(move) - set(remove)) | set(add)))


def _draw(rng, tenths):
    """Integer comparison using the original two MT words and threshold."""
    ticket = (rng.getrandbits(27) << 26) | rng.getrandbits(26)
    return ticket < (tenths << 53)//10


def mutate(plan, rng, donors=()):
    """One to three small edits. Mostly timing, movement and firing."""
    plan = list(plan)
    note = []
    for _ in range(rng.choice((1, 1, 1, 2, 2, 3))):
        n = len(plan)
        i, k = rng.randrange(n), rng.choice((1, 1, 2, 3, 4, 6, 8, 12))
        kind = rng.choice(("wait", "hold", "drop", "drop", "fire", "cease", "push", "slide",
                           "sprint", "nudge", "swap", "cross"))
        if kind == "wait":
            plan[i:i] = [()]*k
        elif kind == "hold":
            plan[i:i] = [plan[i]]*min(k, 4)
        elif kind == "drop":
            # Prefer deleting idle time. Any decision can still be removed.
            idle = [j for j in range(n) if not plan[j]]
            if idle and _draw(rng, 7):
                i = rng.choice(idle)
            del plan[i:i+min(k, 4)]
        elif kind == "fire":
            plan[i:i+k] = [_set(a, add=("ATTACK",)) for a in plan[i:i+k]]
        elif kind == "cease":
            shots = [j for j in range(n) if "ATTACK" in plan[j]]
            if shots:
                i = rng.choice(shots)
            plan[i:i+k] = [_set(a, ("ATTACK",)) for a in plan[i:i+k]]
        elif kind == "push":
            plan[i:i+k] = [_set(a, ("MOVE_BACKWARD",), ("MOVE_FORWARD",)) for a in plan[i:i+k]]
        elif kind == "slide":
            side = rng.choice((("MOVE_LEFT", "MOVE_RIGHT"), ("MOVE_RIGHT", "MOVE_LEFT")))
            plan[i:i+k] = [_set(a, side[1:], side[:1]) for a in plan[i:i+k]]
        elif kind == "sprint":
            # Holding SPEED covers the same ground in fewer decisions.
            moving = [j for j in range(n) if "MOVE_FORWARD" in plan[j]]
            if moving:
                i = rng.choice(moving)
            plan[i:i+k] = [_set(a, add=("SPEED",)) if "MOVE_FORWARD" in a else a
                           for a in plan[i:i+k]]
            if k > 1 and _draw(rng, 7):
                del plan[i+k//2:i+k]
        elif kind == "nudge":
            side = rng.choice(("TURN_LEFT", "TURN_RIGHT"))
            other = "TURN_RIGHT" if side == "TURN_LEFT" else "TURN_LEFT"
            plan[i:i+1] = [_set(plan[i], (other,), (side,))]
        elif kind == "swap":
            j = min(n-1, i+k)
            plan[i], plan[j] = plan[j], plan[i]
        elif kind == "cross" and donors:
            # Join two good plans near the same distance from the exit.
            other = rng.choice(donors)
            back = rng.randrange(20, min(len(plan), len(other))-20)
            plan = plan[:len(plan)-back] + list(other[len(other)-back:])
        note.append(kind)
    return tuple(plan[:700]), "+".join(note)


class Seeds:
    def __init__(self, start):
        self.next = start

    def take(self, n):
        first, self.next = self.next, self.next+n
        return range(first, first+n)


def score(pool, plans, seeds):
    wins = [0]*len(plans)
    for i, _, status, _ in pool.play([(i, s, p) for s in seeds for i, p in enumerate(plans)]):
        wins[i] += status == "exit"
    return wins


def improve(pool, start, out, seconds, seed=1, first=PRACTICE):
    rng, seeds = Random(seed), Seeds(first)
    began, best, elite, history = time.monotonic(), tuple(start), [tuple(start)], []
    while time.monotonic() - began < seconds:
        # Parents come from the best plan about half the time.
        batch, seen = [], {best}
        while len(batch) < STAGES[0][0]:
            parent = best if _draw(rng, 5) else rng.choice(elite)
            child, note = mutate(parent, rng, elite)
            if child not in seen and len(child) > 40:
                seen.add(child)
                batch.append([child, note, 0, 0])
        for keep, games in STAGES:
            batch.sort(key=lambda r: (-r[2]*1000//max(1, r[3]), len(r[0])))
            batch = batch[:keep]
            wins = score(pool, [r[0] for r in batch], seeds.take(games))
            for row, w in zip(batch, wins):
                row[2] += w
                row[3] += games
        batch.sort(key=lambda r: -r[2])
        # Decide on starts none of these plans was selected on.
        finalists = [best] + [r[0] for r in batch[:3]]
        wins = score(pool, finalists, seeds.take(EXTRA))
        top = max(range(1, len(finalists)), key=wins.__getitem__)
        accepted = wins[top] > wins[0]
        if accepted:
            best = finalists[top]
        elite = ([best] + [p for p in finalists if p != best] + elite)[:8]
        row = dict(round=len(history)+1, seconds=int(time.monotonic()-began), games=pool.games,
                   best_before=wins[0], challenger=wins[top], of=EXTRA, accepted=accepted,
                   edit=batch[top-1][1] if accepted else None, length=len(best))
        history.append(row)
        (out / "history.json").write_text(json.dumps(history, indent=1))
        (out / "best.json").write_text(json.dumps(best))
        print(json.dumps(row), flush=True)
    return best, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iwad", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--seconds", type=int, default=1200)
    parser.add_argument("--first", type=int, default=PRACTICE, help="first unused practice start")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    plan = [tuple(a) for a in json.loads(args.plan.read_text())]
    with Pool(args.iwad, args.workers) as pool:
        improve(pool, plan, args.out, args.seconds, args.seed, args.first)


if __name__ == "__main__":
    main()
